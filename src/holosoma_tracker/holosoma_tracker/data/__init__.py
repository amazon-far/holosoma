"""Release tooling for the training corpus of Holosoma-Local: build, verify, expand and rebuild.

Clips ship compact (root pose and joint positions per frame); ``holosoma-tracker-data expand`` rebuilds Holosoma
motion NPZs with MuJoCo forward kinematics on the G1 model and the training recipe's velocity convention. See
``DATASET_CARD.md`` for the composition, licenses and attribution of each source.
"""
