"""Génère de nouvelles images de factures synthétiques inédites pour tester le modèle fine-tuné."""

import json
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _fmt_num(val: float) -> str:
    s = f"{val:,.2f}".replace(",", " ").replace(".", ",")
    return s


def _fmt_date(iso_date: str) -> str:
    y, m, d = iso_date.split("-")
    return f"{d}/{m}/{y}"


def render_invoice(label: dict, out_path: Path, accent_hex: str = "#0B5D51", soft_hex: str = "#EAF4F2"):
    W, H = 1200, 1697
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(62, bold=True)
    f_num = _load_font(34, bold=True)
    f_sec = _load_font(20, bold=True)
    f_sub = _load_font(28, bold=True)
    f_body = _load_font(24, bold=False)
    f_body_b = _load_font(24, bold=True)
    f_foot = _load_font(18, bold=True)

    # Bandeau supérieur
    draw.rectangle([0, 0, W, 16], fill=accent_hex)

    # Titre + numéro
    draw.text((80, 72), "FACTURE", fill=accent_hex, font=f_title)
    num_bbox = draw.textbbox((0, 0), label["numero"], font=f_num)
    draw.text((W - 80 - (num_bbox[2] - num_bbox[0]), 94), label["numero"], fill=accent_hex, font=f_num)

    # Boîte métadonnées (date, échéance, règlement)
    draw.rectangle([80, 238, W - 80, 358], fill=soft_hex)
    cols = [
        (104, "DATE DE FACTURE", _fmt_date(label["date"])),
        (456, "ÉCHÉANCE", _fmt_date(label["date_echeance"])),
        (816, "RÈGLEMENT", label["mode_paiement"]),
    ]
    for x, head, val in cols:
        draw.text((x, 262), head, fill=accent_hex, font=f_sec)
        draw.text((x, 298), val, fill="#1F2937", font=f_sub)

    # Fournisseur et Client
    draw.text((80, 418), "FOURNISSEUR", fill=accent_hex, font=f_sec)
    draw.text((80, 458), label["fournisseur"]["nom"], fill="#111827", font=f_sub)
    draw.text((80, 508), label["fournisseur"]["adresse"], fill="#374151", font=f_body)
    draw.text((80, 544), label["fournisseur"]["ville"], fill="#374151", font=f_body)

    draw.text((630, 418), "CLIENT", fill=accent_hex, font=f_sec)
    draw.text((630, 458), label["client"]["nom"], fill="#111827", font=f_sub)
    draw.text((630, 508), label["client"]["adresse"], fill="#374151", font=f_body)
    draw.text((630, 544), label["client"]["ville"], fill="#374151", font=f_body)

    # Tableau des lignes
    y = 650
    draw.rectangle([80, y, W - 80, y + 72], fill=accent_hex)
    draw.text((104, y + 22), "Désignation", fill="white", font=f_body_b)
    draw.text((610, y + 22), "Qté", fill="white", font=f_body_b)
    draw.text((700, y + 22), "Prix unitaire HT", fill="white", font=f_body_b)
    draw.text((970, y + 22), "Montant HT", fill="white", font=f_body_b)

    y += 72
    row_h = 74
    for idx, line in enumerate(label["lignes"]):
        if idx % 2 == 1:
            draw.rectangle([80, y, W - 80, y + row_h], fill="#F5F9F8")
        draw.text((104, y + 22), line["designation"], fill="#1F2937", font=f_body)

        q_txt = str(line["quantite"])
        q_w = draw.textbbox((0, 0), q_txt, font=f_body)[2]
        draw.text((648 - q_w, y + 22), q_txt, fill="#1F2937", font=f_body)

        p_txt = _fmt_num(line["prix_unitaire_ht"])
        p_w = draw.textbbox((0, 0), p_txt, font=f_body)[2]
        draw.text((870 - p_w, y + 22), p_txt, fill="#1F2937", font=f_body)

        m_txt = _fmt_num(line["montant_ht"])
        m_w = draw.textbbox((0, 0), m_txt, font=f_body)[2]
        draw.text((1095 - m_w, y + 22), m_txt, fill="#1F2937", font=f_body)

        y += row_h

    draw.line([80, y, W - 80, y], fill=accent_hex, width=3)

    # Totaux
    y_tot = y + 52
    draw.text((80, y_tot), f"Devise : {label['devise']}", fill=accent_hex, font=f_body_b)

    draw.text((608, y_tot), "Total HT", fill="#374151", font=f_body)
    ht_txt = _fmt_num(label["total_ht"])
    ht_w = draw.textbbox((0, 0), ht_txt, font=f_body)[2]
    draw.text((1095 - ht_w, y_tot), ht_txt, fill="#111827", font=f_body)

    y_tot += 62
    draw.text((608, y_tot), f"TVA ({label['taux_tva']} %)", fill="#374151", font=f_body)
    tva_txt = _fmt_num(label["montant_tva"])
    tva_w = draw.textbbox((0, 0), tva_txt, font=f_body)[2]
    draw.text((1095 - tva_w, y_tot), tva_txt, fill="#111827", font=f_body)

    y_tot += 58
    draw.rectangle([585, y_tot, W - 80, y_tot + 76], fill=accent_hex)
    draw.text((608, y_tot + 20), "Total TTC", fill="white", font=f_sub)
    ttc_txt = _fmt_num(label["total_ttc"])
    ttc_w = draw.textbbox((0, 0), ttc_txt, font=f_sub)[2]
    draw.text((1095 - ttc_w, y_tot + 20), ttc_txt, fill="white", font=f_sub)

    # Pied de page
    draw.text((80, H - 96), "DOCUMENT FICTIF  /  SANS VALEUR COMMERCIALE", fill=accent_hex, font=f_foot)
    draw.text((W - 120, H - 96), "1 / 1", fill="#374151", font=f_foot)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=95)


def main():
    # 1. Copier facture_00001.jpg comme facture_example.jpg (cf. notebook / slides du cours)
    src_example = Path("factures/images/facture_00001.jpg")
    if src_example.exists():
        shutil.copy2(src_example, Path("facture_example.jpg"))

    # 2. Créer 2 factures inédites hors dataset avec vérité terrain
    new_invoices = [
        (
            "nouvelles_factures/facture_nouvelle_01.jpg",
            "#0B5D51",
            "#EAF4F2",
            {
                "numero": "FAC-2026-00901",
                "date": "2026-11-18",
                "date_echeance": "2026-12-18",
                "mode_paiement": "Chèque",
                "devise": "MAD",
                "fournisseur": {
                    "nom": "Atlas Systèmes SARL",
                    "adresse": "42, boulevard Zerktouni",
                    "ville": "Casablanca",
                },
                "client": {
                    "nom": "Noor Ingénierie SA",
                    "adresse": "19, avenue Mohammed V",
                    "ville": "Rabat",
                },
                "lignes": [
                    {
                        "designation": "Écran 27 pouces 4K",
                        "quantite": 4,
                        "prix_unitaire_ht": 2850.5,
                        "montant_ht": 11402.0,
                    },
                    {
                        "designation": "Clavier mécanique sans fil",
                        "quantite": 7,
                        "prix_unitaire_ht": 640.0,
                        "montant_ht": 4480.0,
                    },
                    {
                        "designation": "Câble HDMI 2.1",
                        "quantite": 12,
                        "prix_unitaire_ht": 85.25,
                        "montant_ht": 1023.0,
                    },
                    {
                        "designation": "Station d'accueil USB-C",
                        "quantite": 3,
                        "prix_unitaire_ht": 920.0,
                        "montant_ht": 2760.0,
                    },
                ],
                "total_ht": 19665.0,
                "taux_tva": 20,
                "montant_tva": 3933.0,
                "total_ttc": 23598.0,
            },
        ),
        (
            "nouvelles_factures/facture_nouvelle_02.jpg",
            "#1E3A8A",
            "#EFF6FF",
            {
                "numero": "FAC-2026-00902",
                "date": "2026-12-03",
                "date_echeance": "2027-01-02",
                "mode_paiement": "Espèces",
                "devise": "EUR",
                "fournisseur": {
                    "nom": "Maghreb Cloud Conseil SARL",
                    "adresse": "88, rue de la Liberté",
                    "ville": "Tanger",
                },
                "client": {
                    "nom": "Rif Logistique SARL",
                    "adresse": "15, avenue des FAR",
                    "ville": "Fès",
                },
                "lignes": [
                    {
                        "designation": "Disque SSD NVMe 2 To",
                        "quantite": 5,
                        "prix_unitaire_ht": 149.9,
                        "montant_ht": 749.5,
                    },
                    {
                        "designation": "Switch Gigabit 16 ports",
                        "quantite": 2,
                        "prix_unitaire_ht": 185.0,
                        "montant_ht": 370.0,
                    },
                    {
                        "designation": "Onduleur 1500 VA",
                        "quantite": 3,
                        "prix_unitaire_ht": 210.5,
                        "montant_ht": 631.5,
                    },
                ],
                "total_ht": 1751.0,
                "taux_tva": 10,
                "montant_tva": 175.1,
                "total_ttc": 1926.1,
            },
        ),
    ]

    gt_path = Path("nouvelles_factures/ground_truth.jsonl")
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    with gt_path.open("w", encoding="utf-8") as f:
        for img_path, accent, soft, label in new_invoices:
            render_invoice(label, Path(img_path), accent_hex=accent, soft_hex=soft)
            f.write(json.dumps({"image": img_path, "label": label}, ensure_ascii=False) + "\n")
    print("Factures générées avec succès :", len(new_invoices), "+ facture_example.jpg")


if __name__ == "__main__":
    main()
