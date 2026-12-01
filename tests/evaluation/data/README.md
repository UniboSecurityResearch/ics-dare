Test files of ipal_evaluate v1.3.2 (MIT, `evaluation/LICENSE-ipal_evaluate`):
`testfile-2.ipal.gz` and `attacks-2.json` from its `misc/tests/`, and
`testfile-2.expected.json` = its `tests/snapshots/validation/test_test_file_testfile-2.ipal.gz`
(the reference output of `ipal-evaluate` on them; JSON with `###IGNORE-LINE###` lines
for the values that change between runs, so it is compared line by line, as ipal_evaluate's
own tests do, not loaded with `json.load`).
They hold only timestamps, labels and alarms, no process data.
