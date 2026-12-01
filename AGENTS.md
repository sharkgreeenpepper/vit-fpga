# Repository Collaboration & Git Workflow Rules (`AGENTS.md`)

## 1. Branch & Pull Request Policy (Mandatory)
- **Direct pushes to `main` are strictly prohibited.** Never run `git push origin main` or force-push to `main`.
- All changes (RTL, HLS, simulation, Python models, scripts, and experiment reports) must be developed on a dedicated branch created from `main`:
  - `feat/<short-name>` for new features or architecture milestones
  - `exp/<short-name>` for ablation/verification experiments
  - `fix/<short-name>` for bug fixes
  - `docs/<short-name>` for thesis/report documentation updates
- Push changes to the remote feature branch (`git push -u origin <branch>`) and merge into `main` **only via GitHub Pull Request (PR)** after verification passes.

## 2. Repository Hygiene & Third-Party Isolation
- Keep `.gitignore` clean: never commit `mypaper/third_party/`, external reference repositories, Vivado `build/`, `*.dcp`, `*.log`, `*.jou`, `*.xsa`, `*.bit`, or generated `.hex` test vectors.
- Preserve attribution and license boundaries: never mix third-party code or ASIC/VGG16 baseline data into FPGA/ViT experimental claims.

## 3. Verification Before Opening a PR
- Python changes in `vit_z7035/` must pass `python -m unittest discover -s tests -v`.
- RTL/SoC changes in `mypaper/` must pass the relevant Vivado XSim testbench (`*_PASS`) and Vivado Synthesis/Implementation checks without unrecorded errors.
- Clearly label simulation, synthesis, post-route implementation, and board-measured evidence boundaries in all `.md` reports.
