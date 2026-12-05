# Final SOP submission (December 2026)

| File | What |
|---|---|
| `SOP_Final_Presentation.pdf` | slide deck (19 slides, 16:9), the one to present |
| `SOP_Final_Report_Detailed.pdf` / `.docx` | detailed report, 14 pages, all required sections |
| `SOP_Final_Report_IEEE.pdf` / `.docx` | same work in the IEEE Transactions template, 6 pages |

`source/` rebuilds them: `figs.py` (figures), `content.py` (text shared by both reports), `build_reports.py` (writes the .docx files; needs python-docx and the IEEE template converted to .docx), `slides.html` (print to PDF from Chrome at 13.333 × 7.5 in).
