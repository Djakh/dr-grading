# Document generators

All reports, the paper and the slide decks are generated from the files in `results/`, so every number in them
matches the experiments.

```bash
pip install playwright && playwright install chromium     # PDF rendering
npm install pptxgenjs                                      # slide decks
python -m docs.diagrams          # pipeline + app architecture diagrams
python -m docs.app_screens       # screenshots of the running app
python -m docs.report1 && python -m docs.report2 && python -m docs.final_report && python -m docs.paper
python -c "from docs.common import load_all; from docs.analysis import facts; from docs.narrative import write_json; d=load_all(); write_json(d, facts(d))"
PPTX_SKILL=<path to apply_theme.js folder> node docs/deck1.js   # deck2.js, deck3.js
```

Edit `docs/common.py` (AUTHOR, UNIVERSITY, SUPERVISOR, REPO_URL) and `docs/deck_common.js` (META) to put your name on everything,
or edit the generated PDF/PPTX files directly.
