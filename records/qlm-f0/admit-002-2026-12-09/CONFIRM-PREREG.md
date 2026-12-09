# ADMIT-002 confirmation, pre-registered 2026-12-09 00:45 (before the confirmation run)
Chosen on dev stories 60-119: arm A (content memory admits the prompt only; story read admits every sentence) as primary,
arm D (content memory prompt only; read prompt + last generated sentence) as secondary. Nothing fitted.
Confirmation stories: usable stories 120 onwards of dev 5000-6999 (unseen by ADMIT-001 and ADMIT-002 dev), S=3,
arms base, A, D. Same harness (admit2.py), same seeds rule.
Primary predictions for A vs base (story-level 95% CI):
  1. rep3 lower (CI below 0);
  2. topicality not lower by more than 0.03 (CI lower bound > -0.03 counts as confirmed; otherwise reported as a cost);
  3. free-running bits at k=7 lower (CI below 0);
  4. restarts/story within 0.2 of base.
Reported regardless: genuine-context price (expected +0.1 to +0.2 bits/token), names kept, new names, J1.
