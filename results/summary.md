# Results

Run on 2026-12-10, CPU only (4 threads), depth noise 1 mm, wall time 9 min. Test scenes use seeds never used in training.

Spacing: "spaced" draws the gap between object footprints from 0 to 5 cm (the training range); "tight" draws it from 0 to 6 mm offline and uses 4 mm in the closed loop, so parts nearly touch.

## Offline: are the proposed grasps correct?

| spacing | mix | method | scenes | proposals per scene | precision | objects with a correct grasp | robot's first grasp correct | ms per image |
|---|---|---|---|---|---|---|---|---|
| spaced | standard | learned | 300 | 3.0 | 95.4% | 859 of 900 (95.4%) | 95.7% | 9.6 |
| spaced | standard | pca | 300 | 3.0 | 93.3% | 840 of 900 (93.3%) | 95.7% | 1.0 |
| spaced | with_l | learned | 300 | 4.0 | 77.9% | 847 of 900 (94.1%) | 94.7% | 11.1 |
| spaced | with_l | pca | 300 | 3.0 | 60.0% | 540 of 900 (60.0%) | 55.3% | 1.0 |
| tight | standard | learned | 300 | 3.0 | 87.1% | 784 of 900 (87.1%) | 90.0% | 10.8 |
| tight | standard | pca | 300 | 3.0 | 83.4% | 748 of 900 (83.1%) | 84.7% | 1.0 |
| tight | with_l | learned | 300 | 4.0 | 70.9% | 780 of 900 (86.7%) | 84.7% | 9.1 |
| tight | with_l | pca | 300 | 3.0 | 53.0% | 476 of 900 (52.9%) | 52.0% | 1.0 |

## Closed loop: full pick and place in simulation

| spacing | mix | method | objects | grasped | placed in tray | placed, L shapes only | wall contact picks |
|---|---|---|---|---|---|---|---|
| spaced | standard | learned | 120 | 120 | 120 of 120 (100.0%) | n/a | 0 |
| spaced | standard | pca | 120 | 120 | 120 of 120 (100.0%) | n/a | 0 |
| spaced | with_l | learned | 120 | 120 | 120 of 120 (100.0%) | 65 of 65 | 0 |
| spaced | with_l | pca | 120 | 120 | 120 of 120 (100.0%) | 65 of 65 | 0 |
| tight | standard | learned | 120 | 118 | 118 of 120 (98.3%) | n/a | 1 |
| tight | standard | pca | 120 | 117 | 117 of 120 (97.5%) | n/a | 1 |
| tight | with_l | learned | 120 | 120 | 120 of 120 (100.0%) | 65 of 65 | 1 |
| tight | with_l | pca | 120 | 115 | 115 of 120 (95.8%) | 62 of 65 | 1 |

Failure reasons (closed loop):

- spaced, learned: none
- spaced, pca: none
- tight, learned: grasp slipped 2
- tight, pca: grasp slipped 8
