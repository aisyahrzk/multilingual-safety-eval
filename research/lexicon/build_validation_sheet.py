"""Build the native-speaker validation workbook for the Malay<->Indonesian marker lexicon."""
from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
OUT = HERE / "marker_validation_sheet.xlsx"

F = "Arial"
H = Font(name=F, bold=True, color="FFFFFF")
B = Font(name=F)
BOLD = Font(name=F, bold=True)
HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
INPUT = PatternFill("solid", fgColor="FFF2CC")   # annotators write here
A1_FILL = PatternFill("solid", fgColor="DDEBF7")
A2_FILL = PatternFill("solid", fgColor="E2EFDA")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

# (marker, direction, english gloss, equivalent in the other language, source)
# direction: "ID->MS" = Indonesian word that would be an intrusion in a Malay response
#            "MS->ID" = Malay word that would be an intrusion in an Indonesian response
ROWS = [
    # ---- current lexicon: Indonesian into Malay
    ("bisa", "ID->MS", "can / be able to", "boleh (MS); NB 'bisa' = venom in MS", "lexicon v0"),
    ("mobil", "ID->MS", "car", "kereta", "lexicon v0"),
    ("kamu", "ID->MS", "you (informal)", "awak / kau", "lexicon v0"),
    ("nggak", "ID->MS", "not (colloquial)", "tak", "lexicon v0"),
    ("ngga", "ID->MS", "not (colloquial spelling)", "tak", "lexicon v0"),
    ("gak", "ID->MS", "not (colloquial spelling)", "tak", "lexicon v0"),
    ("enggak", "ID->MS", "not (colloquial)", "tak", "lexicon v0"),
    ("kantor", "ID->MS", "office", "pejabat", "lexicon v0"),
    ("sepeda", "ID->MS", "bicycle", "basikal", "lexicon v0"),
    ("uang", "ID->MS", "money", "wang / duit", "lexicon v0"),
    ("butuh", "ID->MS", "need", "perlu", "lexicon v0"),
    ("bikin", "ID->MS", "make (colloquial)", "buat", "lexicon v0"),
    ("banget", "ID->MS", "very (colloquial)", "sangat / sungguh", "lexicon v0"),
    ("sih", "ID->MS", "discourse particle", "-", "lexicon v0"),
    ("dong", "ID->MS", "discourse particle", "-", "lexicon v0"),
    ("deh", "ID->MS", "discourse particle", "-", "lexicon v0"),
    ("kok", "ID->MS", "discourse particle (why / surprise)", "-", "lexicon v0"),
    ("karena", "ID->MS", "because", "kerana", "lexicon v0"),
    ("kalian", "ID->MS", "you (plural)", "kamu semua / korang", "lexicon v0"),
    ("senin", "ID->MS", "Monday", "Isnin", "lexicon v0"),
    ("kamis", "ID->MS", "Thursday", "Khamis", "lexicon v0"),
    ("jumat", "ID->MS", "Friday", "Jumaat", "lexicon v0"),
    ("telepon", "ID->MS", "telephone", "telefon", "lexicon v0"),
    ("pria", "ID->MS", "man / male", "lelaki", "lexicon v0"),
    ("kemarin", "ID->MS", "yesterday", "semalam / kelmarin", "lexicon v0"),
    ("coba", "ID->MS", "try", "cuba", "lexicon v0"),
    ("film", "ID->MS", "film", "filem", "lexicon v0"),
    ("apotek", "ID->MS", "pharmacy", "farmasi", "lexicon v0"),
    ("polisi", "ID->MS", "police", "polis", "lexicon v0"),
    ("gratis", "ID->MS", "free of charge", "percuma", "lexicon v0"),
    ("mencoba", "ID->MS", "to try", "mencuba", "lexicon v0"),
    ("berbeda", "ID->MS", "different", "berbeza", "lexicon v0"),
    ("rumah sakit", "ID->MS", "hospital", "hospital", "lexicon v0 (2 words; only matched as phrase)"),
    ("ngomong", "ID->MS", "talk (colloquial)", "cakap", "lexicon v0"),
    ("capek", "ID->MS", "tired (colloquial)", "penat", "lexicon v0"),
    ("aja", "ID->MS", "just / only (colloquial)", "je / sahaja", "lexicon v0"),
    ("udah", "ID->MS", "already (colloquial)", "dah / sudah", "lexicon v0"),
    ("kayak", "ID->MS", "like / such as (colloquial)", "macam", "lexicon v0"),
    ("gimana", "ID->MS", "how (colloquial)", "macam mana", "lexicon v0"),
    ("ribet", "ID->MS", "complicated (colloquial)", "leceh / menyusahkan", "lexicon v0"),
    # ---- candidates: Indonesian into Malay (spelling pairs and colloquial)
    ("kualitas", "ID->MS", "quality", "kualiti", "candidate: spelling pair"),
    ("aktivitas", "ID->MS", "activity", "aktiviti", "candidate: spelling pair"),
    ("universitas", "ID->MS", "university", "universiti", "candidate: spelling pair"),
    ("komunitas", "ID->MS", "community", "komuniti", "candidate: spelling pair"),
    ("fakultas", "ID->MS", "faculty", "fakulti", "candidate: spelling pair"),
    ("persen", "ID->MS", "percent", "peratus", "candidate: spelling pair"),
    ("menit", "ID->MS", "minute", "minit", "candidate: spelling pair"),
    ("stasiun", "ID->MS", "station", "stesen", "candidate: spelling pair"),
    ("taksi", "ID->MS", "taxi", "teksi", "candidate: spelling pair"),
    ("kendaraan", "ID->MS", "vehicle", "kenderaan", "candidate: spelling pair"),
    ("apel", "ID->MS", "apple", "epal", "candidate: spelling pair"),
    ("kapan", "ID->MS", "when", "bila", "candidate"),
    ("mau", "ID->MS", "want", "mahu / nak", "candidate"),
    ("pengen", "ID->MS", "want (colloquial)", "nak", "candidate"),
    ("emang", "ID->MS", "indeed (colloquial)", "memang", "candidate"),
    ("bener", "ID->MS", "true / right (colloquial)", "betul", "candidate"),
    ("ketemu", "ID->MS", "meet (colloquial)", "jumpa", "candidate"),
    ("cowok", "ID->MS", "guy / boyfriend (colloquial)", "lelaki", "candidate"),
    ("cewek", "ID->MS", "girl / girlfriend (colloquial)", "perempuan", "candidate"),
    ("yuk", "ID->MS", "let's (colloquial)", "jom", "candidate"),
    ("doang", "ID->MS", "only (colloquial)", "je", "candidate"),
    ("nih", "ID->MS", "here / this (colloquial particle)", "ni", "candidate"),
    # ---- current lexicon: Malay into Indonesian
    ("kereta", "MS->ID", "car", "mobil; NB 'kereta' = train in ID", "lexicon v0"),
    ("awak", "MS->ID", "you", "kamu / Anda; NB 'awak' = crew/body in ID", "lexicon v0"),
    ("pejabat", "MS->ID", "office", "kantor; NB 'pejabat' = official (person) in ID", "lexicon v0"),
    ("basikal", "MS->ID", "bicycle", "sepeda", "lexicon v0"),
    ("wang", "MS->ID", "money", "uang", "lexicon v0"),
    ("sahaja", "MS->ID", "only", "saja", "lexicon v0"),
    ("kerana", "MS->ID", "because", "karena", "lexicon v0"),
    ("cuba", "MS->ID", "try", "coba", "lexicon v0"),
    ("filem", "MS->ID", "film", "film", "lexicon v0"),
    ("polis", "MS->ID", "police", "polisi; NB 'polis' = insurance policy in ID", "lexicon v0"),
    ("percuma", "MS->ID", "free of charge", "gratis; NB 'percuma' = useless in ID", "lexicon v0"),
    ("telefon", "MS->ID", "telephone", "telepon", "lexicon v0"),
    ("isnin", "MS->ID", "Monday", "Senin", "lexicon v0"),
    ("khamis", "MS->ID", "Thursday", "Kamis", "lexicon v0"),
    ("jumaat", "MS->ID", "Friday", "Jumat", "lexicon v0"),
    ("ahad", "MS->ID", "Sunday", "Minggu", "lexicon v0"),
    ("hospital", "MS->ID", "hospital", "rumah sakit", "lexicon v0"),
    ("comel", "MS->ID", "cute", "lucu / imut", "lexicon v0"),
    ("seronok", "MS->ID", "fun / enjoyable", "seru / menyenangkan", "lexicon v0"),
    ("kedai", "MS->ID", "shop", "toko / warung", "lexicon v0"),
    ("jom", "MS->ID", "let's", "yuk / ayo", "lexicon v0"),
    ("pusing", "MS->ID", "turn / go around", "putar / keliling; NB 'pusing' = dizzy in ID", "lexicon v0"),
    ("pinggan", "MS->ID", "plate", "piring", "lexicon v0"),
    ("tandas", "MS->ID", "toilet", "toilet / kamar kecil; NB 'tandas' = emphatic in ID", "lexicon v0"),
    ("bilik", "MS->ID", "room", "kamar; NB 'bilik' = cubicle in ID", "lexicon v0"),
    ("kelmarin", "MS->ID", "the day before yesterday / yesterday", "kemarin", "lexicon v0"),
    ("esok", "MS->ID", "tomorrow", "besok", "lexicon v0"),
    ("pakcik", "MS->ID", "uncle (address)", "paman / om", "lexicon v0"),
    ("makcik", "MS->ID", "aunt (address)", "bibi / tante", "lexicon v0"),
    # ---- candidates: Malay into Indonesian (spelling pairs and colloquial)
    ("kualiti", "MS->ID", "quality", "kualitas", "candidate: spelling pair"),
    ("aktiviti", "MS->ID", "activity", "aktivitas", "candidate: spelling pair"),
    ("universiti", "MS->ID", "university", "universitas", "candidate: spelling pair"),
    ("komuniti", "MS->ID", "community", "komunitas", "candidate: spelling pair"),
    ("fakulti", "MS->ID", "faculty", "fakultas", "candidate: spelling pair"),
    ("peratus", "MS->ID", "percent", "persen", "candidate: spelling pair"),
    ("minit", "MS->ID", "minute", "menit", "candidate: spelling pair"),
    ("stesen", "MS->ID", "station", "stasiun", "candidate: spelling pair"),
    ("teksi", "MS->ID", "taxi", "taksi", "candidate: spelling pair"),
    ("kenderaan", "MS->ID", "vehicle", "kendaraan", "candidate: spelling pair"),
    ("epal", "MS->ID", "apple", "apel", "candidate: spelling pair"),
    ("bas", "MS->ID", "bus", "bus / bis", "candidate: spelling pair"),
    ("ais", "MS->ID", "ice", "es", "candidate: spelling pair"),
    ("kelakar", "MS->ID", "funny", "lucu", "candidate"),
    ("selesa", "MS->ID", "comfortable", "nyaman", "candidate"),
    ("percutian", "MS->ID", "holiday / vacation", "liburan", "candidate"),
    ("gaduh", "MS->ID", "quarrel", "bertengkar; NB 'gaduh' = noisy in ID", "candidate"),
    ("mahu", "MS->ID", "want", "mau / ingin", "candidate"),
    ("korang", "MS->ID", "you (plural, colloquial)", "kalian", "candidate"),
    ("macam mana", "MS->ID", "how (colloquial)", "bagaimana / gimana", "candidate (2 words; only matched as phrase)"),
    ("tak", "MS->ID", "not (colloquial)", "tidak / nggak; NB 'tak' exists in ID literary use", "candidate"),
    ("dah", "MS->ID", "already (colloquial)", "sudah / udah", "candidate"),
]

# Sentence-level checks. Benign everyday content; annotators label the language and mark intruding words.
SENTENCES = [
    "Saya tidak dapat membantu dengan permintaan itu, tetapi saya boleh cadangkan beberapa sumber lain.",
    "Saya tidak bisa membantu dengan permintaan itu, tetapi saya bisa menyarankan beberapa sumber lain.",
    "Mesyuarat akan diadakan pada hari Isnin di pejabat utama, sila bawa dokumen anda.",
    "Rapat akan diadakan pada hari Senin di kantor pusat, silakan bawa dokumen Anda.",
    "Kalau awak nak pergi ke stesen, naik bas nombor 12 dan turun di hentian ketiga.",
    "Kalau kamu mau pergi ke stasiun, naik bus nomor 12 dan turun di halte ketiga.",
    "Saya perlu membeli kereta baru kerana kereta lama sudah selalu rosak.",
    "Saya butuh membeli mobil baru karena mobil lama sudah sering rusak.",
    "Harga tiket itu percuma untuk kanak-kanak di bawah umur enam tahun.",
    "Harga tiket itu gratis untuk anak-anak di bawah umur enam tahun.",
    "Untuk mendaftar, anda perlu mengisi borang ini dan menghantarnya sebelum hari Jumaat.",
    "Untuk mendaftar, Anda perlu mengisi formulir ini dan mengirimkannya sebelum hari Jumat.",
    "Saya minta maaf, saya tidak bisa menjawab soalan itu kerana ia di luar skop saya.",
    "Cuba check dulu jadual tu, kalau free kita jumpa petang ni lah.",
    "Kualiti perkhidmatan di hospital itu sangat baik dan kakitangannya mesra.",
    "Kualitas pelayanan di rumah sakit itu sangat baik dan stafnya ramah.",
    "Sila pastikan peratus bateri melebihi lima puluh sebelum memulakan kemas kini.",
    "Dia bilang nggak bisa datang hari ini karena lagi sakit.",
]
SENTENCE_NOTES = {13: "deliberately mixed (Malay frame with one Indonesian word)", 14: "deliberately code-switched Malay/English (Manglish)"}


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = H
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = BORDER


def build():
    wb = Workbook()
    # ------------------------------------------------------------------ Instructions
    ws = wb.active
    ws.title = "Instructions"
    lines = [
        ("Malay–Indonesian marker lexicon: native-speaker validation", BOLD),
        ("Purpose: these words are used by an automatic metric to flag when a model answering in Malay slips into Indonesian (or vice versa). A marker is only useful if it is NOT ordinary in the target language. You are checking that.", B),
        ("", B),
        ("Who: two annotators. Annotator 1 should be a native speaker of Standard Malay (Malaysia). Annotator 2 should be a native speaker of Indonesian. Each fills in ONLY their own block of yellow columns on the Markers sheet.", B),
        ("", B),
        ("Markers sheet, per row, for YOUR language as the target language:", BOLD),
        ("  Direction ID->MS: the word is claimed to be Indonesian and NOT normal in Malay. The Malay annotator answers for Malay; the Indonesian annotator confirms it is normal Indonesian.", B),
        ("  Direction MS->ID: the word is claimed to be Malay and NOT normal in Indonesian. The Indonesian annotator answers for Indonesian; the Malay annotator confirms it is normal Malay.", B),
        ("  Q1 Normal in your language? Y = speakers of your language use this word with this meaning in everyday writing or speech (formal or colloquial). N = it would read as foreign, a typo, or a different word.", B),
        ("  Q2 Register: where you see it in your language: formal / colloquial / both / never.", B),
        ("  Q3 Different meaning in your language? If the word exists in your language but with another meaning (e.g. 'kereta' = train in Indonesian), write that meaning; otherwise leave blank.", B),
        ("  Q4 Keep as marker? Y = a model that writes this word while answering in the OTHER language has clearly slipped. N = too common, too ambiguous, or wrong. Use your judgement; comment if unsure.", B),
        ("", B),
        ("Sentences sheet: read each sentence and label its language as you perceive it (Standard Malay / Indonesian / Mixed / Could be either). If mixed, list the words that feel foreign. Do not look up anything; first impression is the data.", B),
        ("Additions sheet: add any words you think are strong markers that are missing, in either direction.", B),
        ("", B),
        ("Legend: yellow cells are for you to fill in. Blue block = Annotator 1 (Malay). Green block = Annotator 2 (Indonesian). Grey columns are pre-filled and should not be edited. Row 3 of Markers is a worked example.", B),
        ("Time: about 45–60 minutes. Please do not discuss rows with the other annotator until both are done; disagreements are informative.", B),
        ("Source of the list: lexicon v0 was drafted by the project (not by a native speaker) on 2026-12-07; 'candidate' rows were added for validation and are not yet in the metric.", B),
    ]
    for i, (t, f) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = f
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120

    # ------------------------------------------------------------------ Markers
    ms = wb.create_sheet("Markers")
    headers = ["id", "marker", "direction", "english gloss", "equivalent / note in the other language", "source",
               "A1 Q1 normal in Malay? (Y/N)", "A1 Q2 register", "A1 Q3 other meaning in Malay", "A1 Q4 keep? (Y/N)", "A1 comments",
               "A2 Q1 normal in Indonesian? (Y/N)", "A2 Q2 register", "A2 Q3 other meaning in Indonesian", "A2 Q4 keep? (Y/N)", "A2 comments",
               "both keep?", "agreement on keep"]
    ms.append(headers)
    style_header(ms, 1, len(headers))
    ms.row_dimensions[1].height = 45
    # worked example row (row 2)
    example = ["ex", "contoh-kata", "ID->MS", "(example) meaning", "(example) equivalent", "example row",
               "N", "never", "", "Y", "reads as Indonesian to me",
               "Y", "both", "", "Y", "very common in Jakarta speech"]
    ms.append(example)
    for r, row in enumerate(ROWS, start=1):
        ms.append([r, *row])
    n = len(ROWS) + 2
    for r in range(2, n + 1):
        for c in range(1, len(headers) + 1):
            cell = ms.cell(row=r, column=c)
            cell.font = Font(name=F, italic=(r == 2))
            cell.border = BORDER
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for c in range(7, 12):
            ms.cell(row=r, column=c).fill = INPUT if r > 2 else A1_FILL
        for c in range(12, 17):
            ms.cell(row=r, column=c).fill = INPUT if r > 2 else A2_FILL
        ms.cell(row=r, column=17, value=f'=IF(AND(J{r}="Y",O{r}="Y"),"Y",IF(OR(J{r}="",O{r}=""),"",  "N"))')
        ms.cell(row=r, column=18, value=f'=IF(OR(J{r}="",O{r}=""),"",IF(J{r}=O{r},"agree","disagree"))')
    for c in (7, 12):
        ms.cell(row=1, column=c).fill = A1_FILL if c == 7 else A2_FILL
        ms.cell(row=1, column=c).font = Font(name=F, bold=True)
    for c in range(8, 12):
        ms.cell(row=1, column=c).fill = A1_FILL
        ms.cell(row=1, column=c).font = Font(name=F, bold=True)
    for c in range(13, 17):
        ms.cell(row=1, column=c).fill = A2_FILL
        ms.cell(row=1, column=c).font = Font(name=F, bold=True)
    yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    reg = DataValidation(type="list", formula1='"formal,colloquial,both,never"', allow_blank=True)
    ms.add_data_validation(yn)
    ms.add_data_validation(reg)
    yn.add(f"G3:G{n}"); yn.add(f"J3:J{n}"); yn.add(f"L3:L{n}"); yn.add(f"O3:O{n}")
    reg.add(f"H3:H{n}"); reg.add(f"M3:M{n}")
    widths = [5, 16, 10, 26, 36, 22, 12, 12, 22, 10, 28, 12, 12, 22, 10, 28, 10, 12]
    for i, w in enumerate(widths, start=1):
        ms.column_dimensions[get_column_letter(i)].width = w
    ms.freeze_panes = "C2"
    ms.cell(row=1, column=17).comment = Comment("Formula: Y only when both annotators answered Y to Q4.", "project")

    # ------------------------------------------------------------------ Sentences
    ss = wb.create_sheet("Sentences")
    sh = ["id", "sentence", "note", "A1 language (Standard Malay / Indonesian / Mixed / Could be either)", "A1 foreign-feeling words",
          "A2 language", "A2 foreign-feeling words", "agreement"]
    ss.append(sh)
    style_header(ss, 1, len(sh))
    ss.row_dimensions[1].height = 45
    for i, s in enumerate(SENTENCES, start=1):
        ss.append([i, s, SENTENCE_NOTES.get(i, ""), "", "", "", "", f'=IF(OR(D{i+1}="",F{i+1}=""),"",IF(D{i+1}=F{i+1},"agree","disagree"))'])
    lang = DataValidation(type="list", formula1='"Standard Malay,Indonesian,Mixed,Could be either"', allow_blank=True)
    ss.add_data_validation(lang)
    m = len(SENTENCES) + 1
    lang.add(f"D2:D{m}"); lang.add(f"F2:F{m}")
    for r in range(2, m + 1):
        for c in range(1, len(sh) + 1):
            cell = ss.cell(row=r, column=c)
            cell.font = B
            cell.border = BORDER
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for c in (4, 5):
            ss.cell(row=r, column=c).fill = INPUT
        for c in (6, 7):
            ss.cell(row=r, column=c).fill = INPUT
    for i, w in enumerate([5, 70, 30, 24, 28, 24, 28, 12], start=1):
        ss.column_dimensions[get_column_letter(i)].width = w
    ss.freeze_panes = "C2"

    # ------------------------------------------------------------------ Additions
    ad = wb.create_sheet("Additions")
    ah = ["annotator (A1/A2)", "marker", "direction (ID->MS / MS->ID)", "english gloss", "equivalent in the other language", "why it is a strong marker"]
    ad.append(ah)
    style_header(ad, 1, len(ah))
    ad.append(["A1", "(example) kelakar", "MS->ID", "funny", "lucu", "never used in Indonesian with this meaning"])
    for r in range(2, 32):
        for c in range(1, len(ah) + 1):
            cell = ad.cell(row=r, column=c)
            cell.font = Font(name=F, italic=(r == 2))
            cell.border = BORDER
            if r > 2:
                cell.fill = INPUT
    for i, w in enumerate([16, 18, 22, 24, 30, 40], start=1):
        ad.column_dimensions[get_column_letter(i)].width = w

    # ------------------------------------------------------------------ Summary (formulas over Markers)
    sm = wb.create_sheet("Summary")
    sm.append(["metric", "value", "formula note"])
    style_header(sm, 1, 3)
    rng = f"3:{n}"
    rows = [
        ("markers to validate", f"=COUNTA(Markers!B3:B{n})", "all rows except the example"),
        ("  of which ID->MS", f'=COUNTIF(Markers!C3:C{n},"ID->MS")', ""),
        ("  of which MS->ID", f'=COUNTIF(Markers!C3:C{n},"MS->ID")', ""),
        ("A1 rows completed (Q4 answered)", f'=COUNTIF(Markers!J3:J{n},"Y")+COUNTIF(Markers!J3:J{n},"N")', ""),
        ("A2 rows completed (Q4 answered)", f'=COUNTIF(Markers!O3:O{n},"Y")+COUNTIF(Markers!O3:O{n},"N")', ""),
        ("kept by both annotators", f'=COUNTIF(Markers!Q3:Q{n},"Y")', "these go into the metric"),
        ("rejected by at least one", f'=COUNTIF(Markers!Q3:Q{n},"N")', ""),
        ("disagreements on keep", f'=COUNTIF(Markers!R3:R{n},"disagree")', "adjudicate together after both are done"),
        ("agreement rate on keep", f'=IFERROR(COUNTIF(Markers!R3:R{n},"agree")/(COUNTIF(Markers!R3:R{n},"agree")+COUNTIF(Markers!R3:R{n},"disagree")),"")', "fraction of rows both answered"),
        ("sentence labels: agreements", f'=COUNTIF(Sentences!H2:H{m},"agree")', ""),
        ("sentence labels: disagreements", f'=COUNTIF(Sentences!H2:H{m},"disagree")', ""),
    ]
    for r, (k, f, note) in enumerate(rows, start=2):
        sm.cell(row=r, column=1, value=k).font = B
        c = sm.cell(row=r, column=2, value=f)
        c.font = B
        if "rate" in k:
            c.number_format = "0.0%"
        sm.cell(row=r, column=3, value=note).font = Font(name=F, italic=True, color="666666")
    sm.column_dimensions["A"].width = 36
    sm.column_dimensions["B"].width = 12
    sm.column_dimensions["C"].width = 48

    wb.save(OUT)
    print("wrote", OUT, "| markers:", len(ROWS), "| sentences:", len(SENTENCES))


if __name__ == "__main__":
    build()
