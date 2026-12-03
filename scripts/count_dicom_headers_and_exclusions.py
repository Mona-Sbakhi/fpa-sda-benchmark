"""Counts for the revision placeholders: DICOM header properties (RSNA adults, NIH children, VinDr-PCXR)
and VinDr-PCXR exclusions by finding.

Reads DICOM headers only (no pixel data), applies no model, and writes counts only (no image, patient or
label identifiers), so it can be run on the computer that holds the data under the VinDr-PCXR data use
agreement. It does not repeat the confirmatory test.

usage:
  python count_dicom_headers_and_exclusions.py rsna  --zip rsna.zip            --out counts_rsna.json
  python count_dicom_headers_and_exclusions.py vindr --data /path/to/vindr-pcxr --out counts_vindr.json
  (optional for vindr: --labels image_labels_train.csv image_labels_test.csv, as for pedicxr_run.py)

Selection rules are copied from the scripts that produced the results:
  RSNA: scripts/ext_paed_features.py and scripts/rsna_resplit.py -- classes 'Normal' and 'Lung Opacity';
        age from the DICOM PatientAge header; children 1-17 years (first external test), adults 18-100.
  VinDr-PCXR: pedicxr_kit/pedicxr_run.py, find_labels() and prepare() -- positive if any radiologist row
        has any column containing 'pneumonia'; negative if every row has 'No finding' and no other finding;
        all other labelled images are excluded; selected images without a DICOM file are dropped.
        The selected count is checked against the confirmatory test (7,140 images: 6,050 negative, 1,090 positive).
Requires: pydicom (and pandas for rsna).
"""
import argparse, collections, csv, glob, io, json, os, sys, zipfile
from pathlib import Path

EXPECTED_VINDR = {"selected_with_dicom": 7140, "negative": 6050, "positive": 1090}   # results_pedicxr.json
KEYS = ("MONOCHROME1", "VOILUTSequence", "WindowCenter_or_Width", "ModalityLUTSequence", "Rescale_not_identity")


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def header_props(ds):
    """Properties that the feature scripts ignore, except PhotometricInterpretation (MONOCHROME1 inverted)."""
    def has(tag):
        v = getattr(ds, tag, None)
        return v is not None and str(v).strip() != ""
    slope, inter = _num(getattr(ds, "RescaleSlope", None), 1.0), _num(getattr(ds, "RescaleIntercept", None), 0.0)
    return {"MONOCHROME1": str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME1",
            "VOILUTSequence": has("VOILUTSequence"),
            "WindowCenter_or_Width": has("WindowCenter") or has("WindowWidth"),
            "ModalityLUTSequence": has("ModalityLUTSequence"),
            "Rescale_not_identity": slope != 1.0 or inter != 0.0}


def tally(props_list):
    c = collections.Counter()
    for p in props_list:
        c.update(k for k, v in p.items() if v)
    out = {"images": len(props_list)}
    out.update({k: c.get(k, 0) for k in KEYS})
    out["VOI_LUT_or_window_any"] = sum(1 for p in props_list if p["VOILUTSequence"] or p["WindowCenter_or_Width"])
    return out


def rsna(args):
    import pandas as pd
    import pydicom
    z = zipfile.ZipFile(args.zip)
    cls = pd.read_csv(z.open("stage_2_detailed_class_info.csv")).drop_duplicates("patientId")
    cls = cls[cls["class"].isin(["Normal", "Lung Opacity"])]
    groups = {"adults_18_100": [], "children_1_17": [], "other_ages": []}
    for k, pid in enumerate(cls["patientId"]):
        ds = pydicom.dcmread(io.BytesIO(z.read(f"stage_2_train_images/{pid}.dcm")), stop_before_pixels=True)
        age = int(str(ds.PatientAge).strip())
        g = "adults_18_100" if 18 <= age <= 100 else "children_1_17" if 1 <= age <= 17 else "other_ages"
        groups[g].append(header_props(ds))
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(cls)}", end="\r", flush=True)
    print()
    return {"dataset": "RSNA (Normal and Lung Opacity)", **{g: tally(v) for g, v in groups.items()}}


def vindr(args):
    import pydicom
    root = args.data
    files = args.labels or [f for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
                            if "label" in os.path.basename(f).lower() and "image" in os.path.basename(f).lower()]
    if not files:
        sys.exit("No label CSV found; pass --labels.")
    rows, cols = {}, set()
    for f in files:
        with open(f, newline="", encoding="utf-8-sig") as fh:
            rd = csv.DictReader(fh)
            idcol = next((c for c in rd.fieldnames if c.lower() in ("image_id", "imageid", "image")), None)
            if idcol is None:
                sys.exit(f"{f}: no image_id column")
            for row in rd:
                labs = {k: v for k, v in row.items() if k != idcol and k.lower() not in ("rad_id", "rad_ids", "radiologist")}
                cols |= set(labs)
                rows.setdefault(row[idcol].strip(), []).append(labs)
    pneu = sorted(c for c in cols if "pneumonia" in c.lower())
    nof = next((c for c in cols if c.lower().replace("_", " ").strip() == "no finding"), None)
    if not pneu or nof is None:      # same stop as pedicxr_run.find_labels(), instead of excluding every image
        sys.exit(f"Label columns not recognised. Found: {sorted(cols)}")
    on = lambda r, c: str(r.get(c, "0")).strip() not in ("", "0", "0.0", "False", "false")
    pos, neg, excluded = [], [], []
    for img, lab_rows in rows.items():
        if any(on(r, c) for r in lab_rows for c in pneu):
            pos.append(img)
        elif all(on(r, nof) and not any(on(r, c) for c in cols if c != nof) for r in lab_rows):
            neg.append(img)
        else:
            excluded.append(img)
    by_finding = collections.Counter()      # an excluded image is counted once under every finding it carries
    no_label = 0
    for img in excluded:
        found = {c for r in rows[img] for c in cols if c != nof and on(r, c)}
        by_finding.update(found)
        no_label += not found
    paths = {}
    for ext in ("dicom", "dcm", "DCM", "DICOM"):
        for p in glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True):
            paths[Path(p).stem] = p
    pos_d, neg_d = [i for i in pos if i in paths], [i for i in neg if i in paths]
    sel = pos_d + neg_d
    props = []
    for k, i in enumerate(sel):
        props.append(header_props(pydicom.dcmread(paths[i], stop_before_pixels=True)))
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(sel)}", end="\r", flush=True)
    print()
    got = {"selected_with_dicom": len(sel), "negative": len(neg_d), "positive": len(pos_d)}
    return {"dataset": "VinDr-PCXR", "label_files": [os.path.basename(f) for f in files],
            "labelled_images": len(rows), "positive_pneumonia": len(pos), "negative_no_finding_only": len(neg),
            "excluded_other_findings": len(excluded),
            "excluded_by_finding_images_counted_under_each_finding": dict(by_finding.most_common()),
            "excluded_without_any_positive_label": no_label,
            "selected_without_dicom": len(pos) + len(neg) - len(sel),
            "selected_with_dicom": len(sel), "selected_with_dicom_by_class": {"negative": len(neg_d), "positive": len(pos_d)},
            "matches_confirmatory_test": got == EXPECTED_VINDR,
            "header_counts_selected": tally(props)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["rsna", "vindr"])
    ap.add_argument("--zip"); ap.add_argument("--data"); ap.add_argument("--labels", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if (a.dataset == "rsna") != bool(a.zip) or (a.dataset == "vindr") != bool(a.data):
        ap.error("rsna needs --zip, vindr needs --data")
    res = rsna(a) if a.dataset == "rsna" else vindr(a)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if a.dataset == "vindr" and not res["matches_confirmatory_test"]:
        print("WARNING: selected images differ from the confirmatory test (7,140; 6,050 negative, 1,090 positive). "
              "Use the same --data folder and --labels as for pedicxr_run.py.", file=sys.stderr)
