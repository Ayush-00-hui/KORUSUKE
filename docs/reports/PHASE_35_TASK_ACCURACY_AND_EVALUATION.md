# KORUSUKE — Phase 35 Task Accuracy & Evaluation Report

**Date:** 2027-01-01 | **Status:** **PASS (unit verified; full 240-case live LLM re-run `NOT RUN` pending compute budget)**

## 1. Critical Resume Defect Reproduced & Fixed

- **Defect in [planner.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/planner.py):**
  On pause/resume, `GoalPlanner.execute_plan()` attempted to rebuild `verif_by_step` by looping `if s.tool == prev_v.task:` — which both:
  1. Raised `AttributeError` (`ActionVerification` has `.action`, not `.task`!), AND
  2. Would allow **step 1's `VERIFIED` result to bleed onto step 2** whenever two steps invoked the same tool (e.g., `s1_ok: system_status` succeeded, `s2_fail: system_status` failed, `s3_cons: power_control` depended on `s2_fail`).
- **Fix:**
  - Added backward-compatible `step_id: str = ""` to `ActionVerification` and `verify_task(..., step_id=...)` in [verifier.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/verifier.py).
  - Added `verifications_by_step: dict[str, ActionVerification]` to `ExecutionPlan` in [planner.py](file:///c:/Users/AYUSH/Desktop/Korusuke/src/korusuke/core/planner.py), keying resume verification **strictly by unique `step_id`**.

## 2. Strengthened Argument-VALUE Evaluator

- Added [eval_v3_5_values.py](file:///c:/Users/AYUSH/Desktop/Korusuke/scripts/eval_v3_5_values.py) with `check_arg_values()` validating:
  - key presence & strict Python types (rejects `bool` for `int`)
  - exact normalized string/number/bool values
  - required substring tokens
- Objective audit of frozen `datasets/eval_v3_independent.jsonl`:
  `{"total_cases": 240, "live_cases": 36, "exact_tool_cases": 20, "has_arg_types": 16, "has_expected_values": 0}`
  (frozen historical eval file preserved untouched; future V4 holdout should populate `expected_values` using `check_arg_values()`).

## 3. Regression Tests

- `test_phase35_resume_keys_verification_by_step_id_not_tool_name` (**PASS** — `s3_cons` blocked because `s2_fail` was not verified; zero bleed from `s1_ok`)
- `test_phase35_exact_arg_value_checker` (**PASS**)
