# CLAUDE.md

## Context

Master's thesis at KU Leuven EAVISE (promotor Manuele Rusci; copromotor and daily supervisor Zijie Ning). Track 1 builds a smart camera sensor node (MCU or MPU
with NPU; target device not chosen yet, see `MCU_Selection/`). Study question: can many cheap low-resolution smart
sensor nodes replace a conventional SDV sensor suite without losing perception or end-to-end driving performance?

Two students share this repository: Michiel (node track, studies `M01`, `M02`, ...) and Kian (system track,
`K01`, ...). Each author must be able to explain and reproduce every script and every result of their studies
(promotor requirement, see `SUPERVISOR_FEEDBACK.md`). So: prefer simple code over clever code, explain changes in
plain terms, and keep the repository navigable by hand.

## Where things are

Documentation has three tiers. Any detail is reachable from `README.md` in at most three links.

1. **Map:** `README.md` (repository map), `DATA.md` (data outside git), `SUPERVISOR_FEEDBACK.md` (what the
   supervisors said, dated).
2. **Per study:** one root folder `<author letter><two-digit number>_<short_name>/`, numbered per author in the order
   started (table in `README.md`). It holds a README (what is here, scripts by role), a plan or report (why, results,
   next) and a dated PROGRESS log. The active studies:
   - `M03_offline_analysis/` (formerly "many-nodes study"): `PROGRESS.md`, `INVENTORY.md`, `report.md`.
   - `M05_carla_node_layouts/` (formerly "Node Placement Study"): `docs/ROADMAP.md` (start at "State at handoff"),
     `docs/PROGRESS.md`, `docs/PREREGISTRATION.md`.
3. **Detail:** one document per experiment, decision or fix, linked from its tier 2 parent.

A new document gets its link from the parent in the same commit. A fact lives in one place; other documents link to
it. A PROGRESS entry is a few lines with a pointer to the detail document.

## Standing rules

**Editing scope**
- Frozen, read-only (import or reference, never edit): `M01_cv_kitti_playground/`, `M02_autoware_nuscenes_replay/`,
  `M04_carla_autoware_baseline/`, `Research_docs/`, `Research_graphics/`. Copy from them only with the user's
  approval, recorded in the study's `COPIED_FROM.md`.
- Ownership: work in the current user's own studies. A study of the other author (`K..` when the user is Michiel,
  `M..` when it is Kian) is edited only on that user's explicit request. Shared and editable by both:
  `MCU_Selection/`, `tools/`, `.claude/` and the root documents.
- A new study: next free number of its author, its own root folder, a README and a PROGRESS log, and a row in the
  `README.md` "Studies" table, all in the same commit. Numbers are never reused or changed.

**Numbers and writing**
- Label every number MEASURED (our runs), SOURCED [n] (IEEE reference), DERIVED (computed from labelled inputs) or
  ASSUMED. Never invent numbers or references.
- Device-neutral wording: a number tied to a specific MCU/MPU is an assumed candidate, not the chosen part.
- Never use em dashes.
- Text that goes to the supervisors (emails, logbook, report, slides) is written by the author. Claude supplies data,
  checks, numbers with sources and notes, not finished prose to send, and every claim in it carries a number or a
  source.

**Compute and runs**
- Machine: RTX 3060 Laptop (6 GB VRAM), WSL about 12 GB RAM, C: nearly full (data and downloads go on D:). Estimate
  VRAM and runtime before any GPU job. CARLA runs alone on the GPU.
- Ask before installing anything over 2 GB.
- Autoware: never in `M03_offline_analysis/`. In `M05_carla_node_layouts/` it runs only in the `nodeplace` container, and
  test runs or nights start only on the user's explicit go.
- Never edit a shell script while a run executes it (bash reads scripts incrementally): check for running processes
  first, or write a new file and swap it in afterwards.

**Code**
- Every script starts with a header: purpose, inputs, outputs, usage.
- Paths: derive them from the script location (`M05_carla_node_layouts/carla_checks/paths.*`,
  `placement/scripts/ps_paths.py`); no absolute `D:/...` paths in code.

**Parallel sessions and logging**
- Other Claude sessions may work in this repository at the same time. Before overwriting a shared or generated file,
  check `git status`, `git log` and its modification time; merge, never regenerate blindly. Stage and commit only
  your own files.
- After every finished script or phase, update the study's PROGRESS log and make a small git commit.

## Agents and review

Subagents run only from the definitions in `.claude/agents/`, when the user asks or at the triggers below. Give each
a narrow scope (files, a diff or a commit range), never "the whole repository". Agents report; the main session
decides what to apply and commits.

| When | Use | Model, effort |
|---|---|---|
| After a finished phase; before a number goes into a report, deck or email | `reviewer` | Sonnet, medium |
| Before a supervisor meeting, report draft, slides or the presentation | `promotor` | Opus, high |
| Weekly, after a large phase, or when the user asks to tidy up or catch up | `housekeeper` | Sonnet, medium |
| After code changes, before committing a script | built-in `/code-review low` (`medium` for runners and queues) | session model |

Everything else stays in the main session.
