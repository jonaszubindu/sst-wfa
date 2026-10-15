# sst-wfa — notes for agents

Spatially and temporally regularised weak-field approximation of SST/CRISP
Ca II 8542 SSTRED cubes, built on fullReg_wfa (J. de la Cruz Rodríguez),
with quicklook plots/movies and Slurm scripts. Counterpart of sst-milne
(Fe I 6302 ME inversions).

- `README.md`: installation (Mac, Linux, Slurm) and usage.
- `HANDOVER.md`: where data/results live, history, problems already
  solved (read before debugging), open decisions.

Working conventions with the owner (Jonas Zbinden):
- He runs jobs on the sml server and the cluster himself; give him
  complete, copy-paste commands (one per code block) and ask for the log
  lines (`grep '^scan'`) or figures back.
- Never commit fullReg_wfa sources here or modify the upstream checkout;
  machine-specific build changes go into `wfa_build/`.
- Keep `wfa_invert.py` identical to fullReg's `getBlos`/`getBhorAzi`:
  run `tests/test_against_fullreg.py` after touching the WFA sums.
- Test every change locally on the test cubes (`tools/make_test_cube.py`,
  with and without `--pad --empty-tuning 2`) before pushing.
- Results (FITS, movies) never go into git (`.gitignore`).
- Commit messages explain why; end them with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Ask before deleting results or anything on the machines.
