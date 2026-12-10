# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or rebuilt | Why |
| --- | --- | --- |
| Q value for each legal stock and order pair | Saved | These are the values learned so far. A table of best orders alone would lose the values of other choices. |
| Visits to each legal pair | Saved | A pair's next learning step depends on how many times it was tried. The total day count cannot tell us this. |
| Stock and day within the current episode | Saved with the shop | They set the starting point of the next day and the time of the next reset. |
| Shop random generator | Saved with the shop | It gives the next demand drawn from the same stream. |
| Agent random generator | Saved separately | It controls exploration and the choice of a random order. Its position can differ from the shop generator's position. |
| Delivery fee, seed, alpha, half-life and epsilon | Saved | The fee sets the cost. The other settings identify the run and control learning. I check them before a resume. |
| Total days trained | Saved | It counts days across sessions. On loading, I check it against the sum of visits and the day in the episode. |
| Format version and file checksum | Saved | The reader checks the version and checks the saved data for damage before training can start. |
| Fixed shop rules, discount factor, legal orders and illegal table entries | Rebuilt from the program and the fee | They follow from this version of the shop. An order that does not fit always has Q value `-inf` and zero visits. |
| Greedy policy, score, optimum, regret and Q hash | Recomputed for evaluation | Each is a result of the current table or shop model. Saving a second copy would allow it to get out of date. |

I use the seed to start two separate random streams. On a resume I restore both streams and go straight to the next day. On the last day of an episode I update Q using the stock left after the sale. Then I reset the shop for the next episode.

Saving only the starting settings and the day count would mean paying for every old day again. A change in the order of random draws could also give the replay a different history. Here the time to resume depends on the table size and the number of new days. In the README example, the split run and the single run printed the same hash of the full Q table. A separate test counts calls to the shop during a resume, since matching hashes alone cannot show whether old days were replayed.

## 2. Tools and storage

| Choice | Alternative I considered | Reason |
| --- | --- | --- |
| JSON checkpoint | A NumPy NPZ file | The shop state is already a small group of named values. I can read the JSON in a text editor. NPZ would take less space for a large table. |
| Python's `argparse` | Click | These commands need flags, help and basic types. Python includes these in `argparse`. |
| Python's `unittest` | pytest | Temporary folders, subprocesses and a call counter cover the main risks. I can run the suite with the same Python that runs the shop. |
| Exact NumPy version in `requirements.txt` | A `uv.lock` file | NumPy is the only library to install. An exact pin gives the same version on a fresh clone. A lockfile would help more if the project had many dependencies. |
| GitHub Actions | A local Git hook | A push starts a test in a clean Linux environment. Each commit gets a result other people can see. A hook would depend on each user installing it. |

I save the legal cells in a fixed order, by stock and then by order size. Each finite Q value can be read back as the same Python float. The word `"inf"` represents an unlimited half-life in JSON. The checksum covers the settings, both tables and both random streams, including the shop state. The separate hash printed by `evaluate` covers just the complete Q table in little-endian float format. This lets two sessions compare their learning results.

## 3. Failure behaviour

For command errors the program writes one short message to standard error and exits with an error code. It checks a resume before saving anything. To save, it closes a temporary file in the same folder and then replaces the output in one step.

| Failure | What the program does | Which test covers it |
| --- | --- | --- |
| Missing input, cut-off file, unreadable JSON or unknown version | Reports the problem. A missing output stays missing and an existing output keeps its bytes. | `test_bad_checkpoints_neither_create_nor_replace_output` |
| A saved number has changed | Rejects the file when the checksum differs. | `test_checksum_detects_a_changed_number` |
| The file has inconsistent tables or an invalid shop or generator state | Rejects the saved state even if its checksum is valid. | `test_invalid_state_is_rejected_even_with_a_valid_checksum` |
| Missing or invalid command argument | Names the argument and leaves the output file alone. | `test_invalid_arguments_leave_existing_output_untouched` |
| Fee, seed or a learning setting differs on resume | Names the setting that differs. The input can safely be the output path. | `test_each_resume_setting_must_match` |
| Output folder is missing or replacement fails | Reports a file error. A failed replacement leaves the old file in place and cleans up the temporary file. | `test_missing_output_directory_is_an_error`, `test_failed_replace_keeps_old_file_and_removes_temp` |

Two people can still resume from the same file at the same time. Both could start from the same day and the last save would win. To support shared training, I would lock the checkpoint from the time it is read until the new state is saved.

## 4. AI-use declaration

I used OpenAI Codex as a coding agent. It copied the three learning functions from my Lab 07 notebook and wrote the training loop, the checkpoint code and the three commands. It also wrote the tests, the dependency file, the GitHub Actions workflow, the README and these design notes.

I used Codex to run the commands in separate Python processes, compare the Q table with the supplied training loop and check that a failed resume keeps the old file. It prepared the Git commits and checked the test runs. The shop model, the reference drivers and the two original learner checks came from the course template.
