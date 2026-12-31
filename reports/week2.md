# Week 2 Report: Aditya Shirole (adityashirole2007)

## Task 1: Running code safely
1. What I tried first: I started with `check_syntax(...)`.
2. What went wrong or confused me: Understanding the code was a little tough, but with some help from LLMs, I worked through it.
3. What I did about it: I used AI and YouTube for help.
4. One thing I understand now: What a sandbox is and why we need it.

## Task 2: The Bug Set
1. What I tried first: I implemented `check_logic` and `check_correct` in `benchmark/validate_code_sets.py`, then started adding entries to `benchmark/bug_set/adityashirole2007.jsonl` using `scripts/add_entry.py` (starting with a correct Kadane's solution in `my_ok.py` and a `pair-sum-count` bug in `my_bug.py` that skips numbers greater than `k`).
2. What went wrong or confused me: A few things tripped me up. First, `tutor/tools/sandbox.py` crashed on Windows because `signal.SIGKILL` doesn't exist here. Second, my first entry had a placeholder description, a mismatched question, and a raw newline inside the JSON string. I also tried adding a C++ `int` overflow bug for `range-sum-queries`, but MinGW GCC 6.3.0 hit an internal compiler error with the sandbox's `-D_GLIBCXX_DEBUG` flag.
3. What I did about it: I guarded the POSIX signal checks (`SIGXFSZ`, `SIGXCPU`, `SIGKILL`) with `hasattr(signal, ...)` in `sandbox.py`. Then I rebuilt `adityashirole2007.jsonl` cleanly using `scripts/add_entry.py` with 4 valid entries: `max-subarray-sum` (`correct`), `pair-sum-count` (`missing_edge_case`), `sliding-window-max` (`off_by_one`), and `min-coins` (`wrong_approach`, greedy instead of DP), and verified everything with `benchmark/validate_code_sets.py`.
4. One thing I understand now: Why the test set has to be built before the tutor tool, why realistic bugs should still pass the sample tests (and why we include a `correct` entry to catch false alarms), and how a checker proves each entry is honest.