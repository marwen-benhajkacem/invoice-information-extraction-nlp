"""
scripts/prepare_corpus.py — Construction du corpus, des références et des splits.

Exécution :
    python -m scripts.prepare_corpus

Entrées  : data/raw/ (lecture seule).
Sorties  :
    data/processed/corpus.jsonl         un document par ligne (texte de référence, métadonnées)
    data/annotations/references.json    vérité terrain par champ {value, status, source}
    data/splits/splits.json             affectation dev / validation / test
    results/tables/annotation_coverage.csv   tableau de couverture des 5 champs

Correspondance annotations officielles → 5 champs (justifiée dans
README.md) :

    SROIE  company → supplier       (présent, annoté)
           date    → invoice_date   (date du ticket, normalisée ISO JJ/MM)
           total   → amount_ttc     (montant total payé, taxes comprises ; cf. limites)
           —       → invoice_number : NON ANNOTÉ (le n° de ticket n'est pas annoté)
           —       → amount_ht      : NON ANNOTÉ
           address : ignoré (une adresse n'est pas un fournisseur)

    Invoice images : voir map_invoice_images() — champs fournis par l'auteur
    dans « Json Data » (annotations non vérifiées manuellement par nous).

Statuts de référence : present / absent / not_annotated / illegible / ambiguous.
Seuls present et absent sont évalués.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from decimal import Decimal
from typing import Any, Optional

from config.settings import (ANNOTATIONS_DIR, FIELDS, PROCESSED_DIR, PROJECT_ROOT, RANDOM_SEED, SPLITS_DIR,
                             TABLES_DIR, ensure_dirs)
from src.data_loader import RawDocument, load_invoice_images, load_sroie
from src.normalization import normalize_date, parse_amount


def ref(value: Any, status: str, source: str, note: str = "") -> dict:
    """Construit une référence {value, status, source, note} pour un champ."""
    return {"value": value, "status": status, "source": source, "note": note}


def not_annotated(source: str) -> dict:
    """Référence d'un champ que le dataset ne fournit pas (exclu de l'évaluation)."""
    return ref(None, "not_annotated", source, "champ non fourni par le dataset")


def _amount_ref(raw: Optional[str], source: str) -> dict:
    if raw is None or str(raw).strip() == "":
        return not_annotated(source)
    na = parse_amount(str(raw))
    if na.value is None:
        return ref(None, "illegible", source, f"montant non interprétable : {raw!r}")
    return ref(str(na.value), "present", source, na.note)


def _date_ref(raw: Optional[str], source: str, day_first: Optional[bool]) -> dict:
    if raw is None or str(raw).strip() == "":
        return not_annotated(source)
    nd = normalize_date(str(raw), day_first=day_first)
    if nd.status == "valid":
        return ref(nd.iso, "present", source, nd.note)
    status = "ambiguous" if nd.status == "ambiguous" else "illegible"
    return ref(None, status, source, f"{nd.note} : {raw!r}")


def map_sroie(doc: RawDocument) -> dict[str, dict]:
    """Annotations SROIE → 5 champs (voir docstring du module)."""
    a = doc.annotations
    src = "official:sroie"
    company = (a.get("company") or "").strip()
    return {
        "supplier": ref(company, "present", src) if company else not_annotated(src),
        # Malaisie : convention jour/mois (vérifiée sur le dev : aucune date MM/JJ observée).
        "invoice_date": _date_ref(a.get("date"), src, day_first=True),
        "invoice_number": not_annotated(src),
        "amount_ht": not_annotated(src),
        "amount_ttc": _amount_ref(a.get("total"), src),
    }


def map_invoice_images(doc: RawDocument) -> dict[str, dict]:
    """
    « Json Data » du dataset d'images → 5 champs.

    Clés observées : invoice.{seller_name, client_name, invoice_number,
    invoice_date, due_date, ...}, subtotal.{tax, discount, total}, items[...].

        seller_name    → supplier        (le VENDEUR, pas client_name)
        invoice_number → invoice_number  (chaîne, zéros initiaux conservés)
        invoice_date   → invoice_date    (format MM/JJ/AAAA observé : jours > 12
                                          en 2e position ; convention US)
        subtotal.total → amount_ttc      (= « Gross worth » du tableau récapitulatif)
        total − tax    → amount_ht       (= « Net worth » : référence DÉRIVÉE des
                                          champs de l'auteur, statut source « derived »)
    """
    a = doc.annotations or {}
    src = "official_unverified:invoice_images"
    inv = a.get("invoice") if isinstance(a.get("invoice"), dict) else {}
    sub = a.get("subtotal") if isinstance(a.get("subtotal"), dict) else {}
    seller = str(inv.get("seller_name") or "").strip()
    number = str(inv.get("invoice_number") or "").strip()
    out = {
        "supplier": ref(seller, "present", src) if seller else not_annotated(src),
        "invoice_date": _date_ref(inv.get("invoice_date"), src, day_first=False),
        "invoice_number": ref(number, "present", src) if number else not_annotated(src),
        "amount_ht": not_annotated(src),
        "amount_ttc": _amount_ref(sub.get("total"), src),
    }
    tax = _amount_ref(sub.get("tax"), src)
    discount = str(sub.get("discount") or "").strip()
    if out["amount_ttc"]["status"] == "present" and tax["status"] == "present":
        if discount:
            out["amount_ht"] = ref(None, "ambiguous", src, "remise présente : HT non dérivable sans ambiguïté")
        else:
            ht = Decimal(out["amount_ttc"]["value"]) - Decimal(tax["value"])
            out["amount_ht"] = ref(str(ht), "present", src + ":derived",
                                   "HT de référence DÉRIVÉ = total − tax (champs de l'auteur)")
    return out


def text_hash(text: Optional[str]) -> Optional[str]:
    """Empreinte md5 du texte normalisé, pour repérer les documents en double."""
    if not text:
        return None
    return hashlib.md5(" ".join(text.split()).upper().encode("utf-8")).hexdigest()


def assign_splits(docs: list[RawDocument]) -> dict[str, str]:
    """
    Séparation reproductible (graine fixe) :
        SROIE : test officiel (347) → « test » ; train officiel (626) → 80 % « dev »,
                20 % « validation ».
        Invoice images : 70 % dev / 15 % validation / 15 % test, en regroupant
                les documents par LOT (batch) n'est pas pertinent ici ; on
                regroupe les DOUBLONS de texte pour qu'ils tombent dans le même split.
    """
    rng = random.Random(RANDOM_SEED)
    splits: dict[str, str] = {}
    sroie_train = sorted(d.document_id for d in docs if d.dataset == "sroie" and d.split == "train")
    rng.shuffle(sroie_train)
    n_val = round(0.2 * len(sroie_train))
    for i, doc_id in enumerate(sroie_train):
        splits[doc_id] = "validation" if i < n_val else "dev"
    for d in docs:
        if d.dataset == "sroie" and d.split == "test":
            splits[d.document_id] = "test"

    inv = [d for d in docs if d.dataset == "invoice_images"]
    groups: dict[str, list[str]] = {}
    for d in inv:
        key = text_hash(d.reference_text) or d.document_id
        groups.setdefault(key, []).append(d.document_id)
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(keys)
    for i, k in enumerate(keys):
        split = "dev" if i < 0.70 * n else ("validation" if i < 0.85 * n else "test")
        for doc_id in groups[k]:
            splits[doc_id] = split
    return splits


def main() -> None:
    """Point d'entrée du script : lit les arguments de la ligne de commande et lance le traitement."""
    ensure_dirs()
    docs = list(load_sroie()) + list(load_invoice_images())
    if not docs:
        print("Aucun document trouvé dans data/raw/. Lancez d'abord : python -m scripts.download_data")
        return
    splits = assign_splits(docs)
    references: dict[str, dict] = {}
    coverage: Counter = Counter()

    # Détection des doublons SROIE entre train et test (même texte).
    hashes: dict[str, list[str]] = {}
    for d in docs:
        h = text_hash(d.reference_text)
        if h:
            hashes.setdefault(h, []).append(d.document_id)

    with (PROCESSED_DIR / "corpus.jsonl").open("w", encoding="utf-8") as out:
        for d in docs:
            refs = map_sroie(d) if d.dataset == "sroie" else map_invoice_images(d)
            references[d.document_id] = refs
            for f in FIELDS:
                coverage[(d.dataset, f, refs[f]["status"])] += 1
            h = text_hash(d.reference_text)
            dup = [x for x in hashes.get(h, []) if x != d.document_id] if h else []
            record = {
                "document_id": d.document_id, "dataset": d.dataset, "document_type": d.document_type,
                "file_path": d.image_path.relative_to(PROJECT_ROOT).as_posix() if d.image_path else None,
                "language": d.language, "official_split": d.split, "split": splits.get(d.document_id),
                "reference_text": d.reference_text, "line_bboxes": d.line_bboxes,
                "ocr_text": None,  # rempli par scripts/run_ocr.py (fichier séparé)
                "supplier_reference": refs["supplier"]["value"],
                "invoice_date_reference": refs["invoice_date"]["value"],
                "invoice_number_reference": refs["invoice_number"]["value"],
                "amount_ht_reference": refs["amount_ht"]["value"],
                "amount_ttc_reference": refs["amount_ttc"]["value"],
                "currency": None,
                "annotation_status": {f: refs[f]["status"] for f in FIELDS},
                "duplicates": dup,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    (ANNOTATIONS_DIR / "references.json").write_text(json.dumps(references, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    (SPLITS_DIR / "splits.json").write_text(json.dumps(splits, indent=1), encoding="utf-8")

    with (TABLES_DIR / "annotation_coverage.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "field", "present", "absent", "not_annotated", "illegible", "ambiguous"])
        for ds in sorted({d.dataset for d in docs}):
            for f in FIELDS:
                w.writerow([ds, f] + [coverage[(ds, f, s)] for s in
                                      ("present", "absent", "not_annotated", "illegible", "ambiguous")])

    split_counts = Counter((d.dataset, splits.get(d.document_id)) for d in docs)
    print(f"Corpus : {len(docs)} documents → data/processed/corpus.jsonl")
    for (ds, sp), n in sorted(split_counts.items()):
        print(f"  {ds:15s} {sp:10s} {n}")
    dups = sum(1 for v in hashes.values() if len(v) > 1)
    print(f"Groupes de textes en double : {dups}")
    print("Couverture → results/tables/annotation_coverage.csv")


if __name__ == "__main__":
    main()
