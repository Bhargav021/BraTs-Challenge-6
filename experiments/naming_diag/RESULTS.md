# CC and ED naming: results of 2026-12-30

All results are exploratory. They use the same 259 out-of-fold P0 patients, or a subset of them, so settings were explored on the scored patients.
"Strict" means the strict scorer functions of `src/metrics/evaluate.py` after D-019 post-processing. `rare` is rare_score (ET, CC, ED), `ckpt` is the checkpoint score.
Intervals are 95% case bootstraps. FA is the number of false-alarm cases, in the order ET, CC, ED.
`stretch.log` (plain Dice in one 128^3 window) and the AUC numbers (`layer_fit.log`, `texture.log`) are not strict-scorer numbers.

## Results

- Baseline, strict, 259: P0 ckpt 0.4897, rare 0.2772, FA 20/43/29. `so_fit.log`, `bundle.log`
- Scale oracle, true name per voxel inside the predicted tumour: rare +0.2990 [+0.2697, +0.3307]. `so.log`, `so.json`, `so_fit.log`
- Scale oracle, majority true name per 4 / 8 / 16 / 32 voxel block: +0.1122 [+0.0873, +0.1390] / +0.0173 [-0.0052, +0.0415] / -0.0844 [-0.1091, -0.0611] / -0.1685 [-0.1944, -0.1452]. Coarse naming cannot reach the ceiling. `so_fit.log`
- Scale oracle, majority true name per predicted piece: +0.0566 [+0.0389, +0.0732]. `so_fit.log`
- Scale oracle, true names only in a band near borders: +0.2282 [+0.2018, +0.2517]. The band is within 2 voxels of a border voxel in the truth and also in the prediction, and includes the outer tumour surface (`scale_oracle.py`, `name_contour2`). `so_fit.log`. The share of tissue voxels inside that band (`band.py`): no log saved.
- One cross-fitted offset per tissue: ET +0.0042 [+0.0008, +0.0079] (every fold picked -1.5), CC -0.0019 [-0.0052, +0.0011] (failed), ED +0.0048 [-0.0010, +0.0118] (not clear). `so_fit.log`
- Two networks, 39 patients: the shift of the patient-median margin is shared between separately trained networks (R1 and P0): correlation in the tissue ET 0.90, CC 0.92, ED 0.96; in NET 0.92, 0.75, 0.81. `two_nets.log`
- Two networks, averaging R1 and P0 (failed): against R1 rare -0.0227 [-0.062, +0.009]; against P0 rare +0.0236 [+0.000, +0.048]. Averaging R1 and R4 against R1: rare -0.0095 [-0.039, +0.013]. `two_nets.log`
- Layer readout, linear, 80 patients, within-patient AUC for CC vs NET (n = 63): raw input 0.884, network output 0.870, enc5 0.526, dec0+raw 0.901 (+0.031 [+0.003, +0.068] over the output). `layer_fit.log`
- Layer readout, ED vs NET (n = 41): raw input 0.588, network output 0.765; no layer beats the output. `layer_fit.log`
- Patch shift of 24 voxels (failed as an explanation): median whole-patient margin offset 0.46 (CC, 10 cases) and 0.44 (ED, 5 cases), against a voxel SD of 9.23 and 3.82. `layer_fit.log`
- Idea C, relabel from the patient's own confident voxels, strict, 259, 176 patients edited (failed, intervals include 0): own rule rare +0.0049 [-0.0011, +0.0111], common direction +0.0054 [-0.0008, +0.0116], common direction and midpoint +0.0067 [-0.0012, +0.0143]; own minus common direction and midpoint -0.0018 [-0.0070, +0.0032]. FA rose with the own rule from 20/43/29 to 20/45/34, which also breaks the frozen ED limit of 31 (`debate/CRITIQUE.md`). `c.log`, rules in `c_rules.json`
- Cut bundle (ET, ED offsets and shared CC brightness rule, cross-fitted), strict, 259 (failed): rare +0.0078 [-0.0007, +0.0161], up in all five folds, but FA 15/42/38 against 20/43/29. `bundle.log`
- Texture and frequency bands, AUC, 259 (no useful gain over network plus brightness): CC net+low+bands minus net+low pooled +0.0066 [-0.0038, +0.0171], within -0.0001 [-0.0129, +0.0129]; ED pooled +0.0007 [-0.0179, +0.0175], within -0.0123 [-0.0295, +0.0025]. Without the network the bands do add to brightness: CC +0.0320, ED +0.0438 pooled. `texture.log`
- Adapter pilot, small second-stage naming network, 700 steps, strict, 259 (failed): ckpt +0.0002 [-0.0020, +0.0024], rare +0.0009 [-0.0032, +0.0051]; FA 21/47/29 against 20/43/29. Training CE was close to P0's. `adapter.log`
- Contrast stretch of T2W, 50 patients, plain Dice: faint cysts (n = 16) CC Dice 0.342 to 0.384, +0.042 [+0.014, +0.076]; other cysts (n = 14) +0.002 [-0.014, +0.020]; all 30: +0.023 [+0.006, +0.045]. `stretch.log`, `stretch.jsonl`
- Contrast stretch, pass marks: median recall in faint cysts 0.26 to 0.35 (mark +0.15, missed); CC Dice in the pooled 30 cyst patients +0.023 (mark +0.03, missed); new false alarms in 20 CC-free patients 0 (met). ED Dice in the other-cyst group got worse: -0.019 [-0.043, -0.002], n = 6. The marks (`debate/CRITIQUE.md`) were frozen for 77 cyst and 77 cyst-free patients, but the run used 30 and 20. Also, 16 of the 30 come from the faintest third, so the pooled +0.023 over-weights faint cysts; reweighted to thirds it is about +0.015 (estimate). `stretch.log`

## Numbers that appear only in prose (no log saved)

- Within-patient AUC and best-cut figures in `debate/BRIEF.md` (facts 2 to 4, 7).
- The critic's and proposer's checks (`debate/crit_*.py`, `reb_1.py`, `chk*.py`), including the false alarms rising to 147 when the patient's level is removed.
- The estimate of the stretch gain over all cyst patients.

## Rerun

From `BraTs-Challenge-6`. One heavy job at a time on the laptop.

    run() { PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/Evals nice -n 19 .venv-eval/bin/python "experiments/naming_diag/$@"; }

    run scale_oracle.py /tmp/so.json   # then: run so_fit.py /tmp/so.json
    run so_fit.py experiments/naming_diag/so.json
    run two_nets.py
    mkdir -p experiments/naming_diag/feats
    run layer_extract.py experiments/naming_diag/feats   # skips files that exist
    run layer_fit.py experiments/naming_diag/feats
    run c_full.py rules                # overwrites c_rules.json and c_x/
    run c_full.py score
    run bundle.py                      # about 6 minutes; needs c_rules.json and c_x/
    run texture.py                     # reuses texture.npy if present
    run stretch.py                     # skips ids already in stretch.jsonl
    run band.py

`adapter.py` needs `adapter.py roi` first: its regions (1.8 GB, `roi/`) were not copied. `train` also reads one `<case>.npy` per patient, which `roi` as saved
does not write (it puts `x` inside the `.npz`). This split should do it (not tested):

    run adapter.py roi
    .venv-eval/bin/python -c "import glob,numpy as np; [np.save(f[:-4]+'.npy',np.load(f)['x']) for f in glob.glob('experiments/naming_diag/roi/*.npz')]"
    for f in 0 1 2 3 4; do STEPS=700 LOG=100 run adapter.py train $f; done
    run adapter.py score
