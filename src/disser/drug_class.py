"""Map raw medication names to a small set of clinically meaningful drug classes.

We do not attempt full ATC mapping (which would need RxNorm or an external
dictionary). Instead we use curated case-insensitive substring patterns that
cover the dominant ICU drug classes plus a few cancer-ICU-specific ones. Drugs
that do not match any pattern are left in the "other" bucket; downstream we
also keep the raw normalised medication name for top-K aggregation, so nothing
is lost.

The class set was chosen to align with the literature on ICU medication-based
predictors (Sikora et al. 2023a/b, Henry et al. 2025) plus the categories the
dissertation methodology requires (vasopressor, antibiotic, opioid, sedative,
antineoplastic).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from disser import config

log = logging.getLogger(__name__)


# Each entry is (class_name, list of substring patterns; case-insensitive).
# Order matters: classes higher in the list win when a name matches several.
# The dissertation reports both class flags and the top-K raw drug aggregation,
# so a wrong class assignment for a rare drug is a small cost.
CLASS_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Vasopressors and inotropes
    ("vasopressor", (
        "norepinephrine", "epinephrine", "phenylephrine", "vasopressin",
        "dopamine", "dobutamine", "ephedrine", "metaraminol", "milrinone",
        "angiotensin",
    )),
    # Antineoplastic / chemotherapy / targeted oncology
    ("antineoplastic", (
        "cisplatin", "carboplatin", "oxaliplatin", "paclitaxel", "docetaxel",
        "doxorubicin", "epirubicin", "daunorubicin", "idarubicin",
        "cyclophosphamide", "ifosfamide", "etoposide", "vincristine", "vinblastine",
        "vinorelbine", "methotrexate", "fluorouracil", "5-fu", "5-fluorouracil",
        "gemcitabine", "irinotecan", "topotecan", "bortezomib", "lenalidomide",
        "thalidomide", "pomalidomide", "bendamustine", "mitomycin", "mercaptopurine",
        "cytarabine", "busulfan", "melphalan", "fludarabine", "azacitidine",
        "decitabine", "imatinib", "dasatinib", "nilotinib", "ibrutinib",
        "rituximab", "trastuzumab", "bevacizumab", "cetuximab", "panitumumab",
        "nivolumab", "pembrolizumab", "atezolizumab", "durvalumab", "ipilimumab",
        "blinatumomab", "brentuximab", "venetoclax", "ruxolitinib",
        "asparaginase", "pegaspargase",
    )),
    # Opioid analgesics
    ("opioid", (
        "fentanyl", "morphine", "hydromorphone", "oxycodone", "oxycontin",
        "hydrocodone", "tramadol", "tapentadol", "methadone", "buprenorphine",
        "codeine", "remifentanil", "sufentanil", "alfentanil", "meperidine",
    )),
    # Sedatives / anxiolytics / antipsychotics
    ("sedative", (
        "midazolam", "lorazepam", "diazepam", "clonazepam", "alprazolam",
        "propofol", "dexmedetomidine", "ketamine", "etomidate",
        "haloperidol", "olanzapine", "quetiapine", "risperidone", "ziprasidone",
        "chlorpromazine",
    )),
    # Neuromuscular blockers (paralytics)
    ("paralytic", (
        "rocuronium", "vecuronium", "cisatracurium", "atracurium",
        "succinylcholine", "pancuronium",
    )),
    # Antibiotics (broad-spectrum subset; this list covers ~90% of ICU prescriptions)
    ("antibiotic", (
        # Beta-lactams
        "penicillin", "amoxicillin", "ampicillin", "piperacillin", "tazobactam",
        "nafcillin", "oxacillin", "ticarcillin", "imipenem", "meropenem",
        "ertapenem", "doripenem", "aztreonam",
        "cefazolin", "cefuroxime", "cefoxitin", "cefotetan", "ceftriaxone",
        "cefotaxime", "ceftazidime", "cefepime", "ceftolozane", "ceftaroline",
        # Glycopeptides / lipoglycopeptides
        "vancomycin", "teicoplanin", "telavancin", "dalbavancin", "oritavancin",
        # Fluoroquinolones
        "ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin",
        # Macrolides / lincosamides
        "azithromycin", "clarithromycin", "erythromycin", "clindamycin",
        # Aminoglycosides
        "gentamicin", "tobramycin", "amikacin", "neomycin", "streptomycin",
        # Tetracyclines
        "doxycycline", "tetracycline", "minocycline", "tigecycline",
        # Other antibacterials
        "metronidazole", "trimethoprim", "sulfamethoxazole", "linezolid",
        "daptomycin", "rifampin", "rifaximin", "fosfomycin", "nitrofurantoin",
        "polymyxin", "colistin",
    )),
    # Antifungals
    ("antifungal", (
        "fluconazole", "itraconazole", "voriconazole", "posaconazole",
        "isavuconazole", "amphotericin", "caspofungin", "micafungin",
        "anidulafungin", "nystatin", "terbinafine", "ketoconazole",
    )),
    # Antivirals
    ("antiviral", (
        "acyclovir", "valacyclovir", "ganciclovir", "valganciclovir",
        "oseltamivir", "remdesivir", "letermovir", "foscarnet", "ribavirin",
    )),
    # Anticoagulants and antiplatelets
    ("anticoagulant", (
        "heparin", "enoxaparin", "dalteparin", "fondaparinux",
        "warfarin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban",
        "argatroban", "bivalirudin",
        "aspirin", "clopidogrel", "ticagrelor", "prasugrel",
    )),
    # Insulin and antidiabetics
    ("insulin", ("insulin",)),
    # Loop and other diuretics
    ("diuretic", (
        "furosemide", "bumetanide", "torsemide", "ethacrynic", "spironolactone",
        "metolazone", "hydrochlorothiazide", "chlorthalidone", "mannitol",
        "acetazolamide",
    )),
    # Corticosteroids and immunosuppressants
    ("steroid", (
        "hydrocortisone", "prednisone", "prednisolone", "methylprednisolone",
        "dexamethasone", "fludrocortisone", "betamethasone",
    )),
    ("immunosuppressant", (
        "tacrolimus", "cyclosporine", "sirolimus", "everolimus",
        "mycophenolate", "azathioprine", "anti-thymocyte", "atg ",
        "alemtuzumab",
    )),
    # Antiemetics / antihistamines
    ("antiemetic", (
        "ondansetron", "granisetron", "palonosetron", "aprepitant",
        "fosaprepitant", "metoclopramide", "prochlorperazine", "promethazine",
        "scopolamine", "diphenhydramine",
    )),
    # Proton pump and H2 blockers
    ("acid_suppression", (
        "pantoprazole", "omeprazole", "lansoprazole", "esomeprazole",
        "famotidine", "ranitidine", "cimetidine",
    )),
    # Antihypertensives that are not sedatives or vasopressors
    ("cardiovascular", (
        "amiodarone", "metoprolol", "labetalol", "esmolol", "diltiazem",
        "verapamil", "amlodipine", "nicardipine", "nitroglycerin", "nitroprusside",
        "hydralazine", "lisinopril", "enalapril", "losartan", "valsartan",
        "carvedilol", "atenolol", "digoxin",
    )),
    # Anticonvulsants (relevant for cancer ICU brain metastasis patients)
    ("anticonvulsant", (
        "levetiracetam", "phenytoin", "fosphenytoin", "valproate", "valproic",
        "lacosamide", "gabapentin", "pregabalin", "carbamazepine",
        "topiramate", "lamotrigine", "phenobarbital",
    )),
    # IV fluids / electrolytes (large volume, important for fluid overload features)
    ("iv_fluid", (
        "sodium chloride 0.9", "lactated ringer", "dextrose ",
        "0.45% sodium chloride", "0.9% sodium chloride", "d5w", "d5ns",
        "albumin",
    )),
    ("electrolyte", (
        "potassium chloride", "potassium phosphate", "magnesium sulfate",
        "magnesium oxide", "calcium gluconate", "calcium chloride",
        "sodium bicarbonate", "phosphate",
    )),
    # Bronchodilators / pulmonary
    ("pulmonary", (
        "albuterol", "ipratropium", "tiotropium", "fluticasone", "salmeterol",
        "budesonide", "formoterol",
    )),
    # Common ICU prophylaxis: anti-aspiration, GI protection, etc., are folded
    # into acid_suppression and anticoagulant above. Keeping the residual.
)


@dataclass(frozen=True)
class DrugClassifier:
    """Compiled regex matchers for fast vectorised classification."""
    patterns: tuple[tuple[str, re.Pattern], ...]

    @classmethod
    def build(cls) -> "DrugClassifier":
        compiled = []
        for name, subs in CLASS_PATTERNS:
            joined = "|".join(re.escape(s) for s in subs)
            compiled.append((name, re.compile(joined, flags=re.IGNORECASE)))
        return cls(tuple(compiled))

    def classify(self, names: pd.Series) -> pd.Series:
        out = pd.Series("other", index=names.index, dtype="string")
        s = names.astype("string").fillna("")
        # Apply patterns in order; first match wins (already covered by skip-mask).
        unassigned = pd.Series(True, index=names.index)
        for cls_name, pat in self.patterns:
            mask = unassigned & s.str.contains(pat, regex=True, na=False)
            if mask.any():
                out.loc[mask] = cls_name
                unassigned.loc[mask] = False
        return out.astype("category")


def class_names() -> list[str]:
    return [c for c, _ in CLASS_PATTERNS] + ["other"]


def main() -> None:
    """Apply the classifier to medication_events.parquet and save tagged output."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(config.LOGS_DIR / "drug_class.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    in_path = config.DATA_PROCESSED / "medication_events.parquet"
    df = pd.read_parquet(in_path)
    log.info("loaded %s (%d rows)", in_path, len(df))

    classifier = DrugClassifier.build()
    df["drug_class"] = classifier.classify(df["medication_norm"])
    out_path = config.DATA_PROCESSED / "medication_events_classified.parquet"
    df.to_parquet(out_path, index=False)
    log.info("wrote %s", out_path)

    counts = df["drug_class"].value_counts()
    pct_other = float(counts.get("other", 0)) / max(1, len(df))
    log.info("class distribution:\n%s", counts.to_string())
    log.info("share unclassified ('other'): %.2f%%", 100 * pct_other)


if __name__ == "__main__":
    main()
