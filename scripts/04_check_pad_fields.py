"""Step 04: Check which PAD-UFES-20 patient-note fields give the diagnosis away."""

import os

import pandas as pd

import medmole_paths as mp

PAD = os.path.join(mp.DATA, "pad_ufes20")
STEP = "04"

GROUPS = {
    "process": ["biopsed"],
    "lesion": ["region", "diameter_1", "diameter_2", "itch", "grew", "hurt",
               "changed", "bleed", "elevation"],
    "patient": ["age", "gender", "fitspatrick", "smoke", "drink", "pesticide",
                "skin_cancer_history", "cancer_history", "background_father",
                "background_mother", "has_piped_water", "has_sewage_system"],
}
NUMERIC = ["age", "diameter_1", "diameter_2"]


def as_categories(s, numeric):
    if numeric:
        out = pd.qcut(s, 5, duplicates="drop").astype(str)
    else:
        out = s.astype(str).str.strip().replace({"UNK": "unknown"})
    return out.where(s.notna(), "missing")


def guess_accuracy(cat, y):
    return pd.crosstab(cat, y).max(axis=1).sum() / len(y)


def main():
    meta = pd.read_csv(os.path.join(PAD, "metadata.csv"))
    y = meta["diagnostic"]
    base = y.value_counts().max() / len(y)
    print(f"{len(meta)} images; always guessing '{y.value_counts().idxmax()}' "
          f"is right {base:.1%} of the time\n")

    block = meta["smoke"].isna().map({True: "missing", False: "present"}).rename("background notes")
    rows = []
    fields = [(g, f) for g, fs in GROUPS.items() for f in fs if f in meta.columns]
    fields.append(("process", "background_block"))
    for group, field in fields:
        cat = block if field == "background_block" else as_categories(meta[field], field in NUMERIC)
        acc = guess_accuracy(cat, y)
        gaps = cat.isin(["missing", "unknown"]).mean()
        rows.append(dict(field=field, group=group, values=cat.nunique(),
                         gaps_pct=round(100 * gaps, 1), guess_acc_pct=round(100 * acc, 1),
                         lift_pct=round(100 * (acc - base), 1)))

    table = pd.DataFrame(rows).sort_values("lift_pct", ascending=False)
    print("one fact at a time (lift = points above always guessing the top diagnosis):")
    print(table.to_string(index=False))

    print("\nshare of each diagnosis whose background notes are missing:")
    print(pd.crosstab(y, block, normalize="index").round(2))
    if "biopsed" in meta.columns:
        print("\nbackground notes missing vs biopsied:")
        print(pd.crosstab(meta["biopsed"], block))

    print("\nvalues in the lesion fields:")
    for field in GROUPS["lesion"]:
        if field in meta.columns and field not in NUMERIC:
            counts = as_categories(meta[field], False).value_counts()
            print(f"  {field:10s} " + ", ".join(f"{v} ({n})" for v, n in counts.head(8).items()))

    out = mp.path(f"{STEP}.1_pad_field_check.csv")
    table.to_csv(out, index=False)
    print(f"\nsaved {STEP}.1_pad_field_check.csv")


if __name__ == "__main__":
    main()
