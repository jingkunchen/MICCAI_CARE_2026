def register():
    import os
    from pathlib import Path
    os.environ["nnUNet_extTrainer"] = str(Path(__file__).resolve().parent)
    from nnunetv2.utilities import find_objects
    from Trainer_DIY import G_M_B_T_trainer
    original = find_objects.recursive_find_trainer_class_by_name
    def lookup(name):
        return G_M_B_T_trainer if name == 'G_M_B_T_trainer' else original(name)
    find_objects.recursive_find_trainer_class_by_name = lookup

    import nnunetv2.inference.predict_from_raw_data as inference
    inference.recursive_find_trainer_class_by_name = lookup
