import os
import shutil

# Paths
orig_root = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Data\NorFisk\NorFisk_v1.0"
manual_root = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Data\NorFisk\NorFiskManualAnnot"
output_root = r"C:\Users\ulrikkbh\Documents\Prosjektoppgave\UWMS\Data\NorFisk\NorFisk_filtered"

species_list = ["salmonid"]

for species in species_list:
    img_dir = os.path.join(orig_root, species, "img")
    manual_ann_dir = os.path.join(manual_root, f"{species} annotations")
    
    out_img_dir = os.path.join(output_root, species, "images")
    out_lbl_dir = os.path.join(output_root, species, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    manual_files = [f for f in os.listdir(manual_ann_dir) if f.endswith(".txt")]

    for ann_file in manual_files:
        base = ann_file.replace(".txt", "")
        # Original file names are PNG
        img_file = base + ".png"

        img_src = os.path.join(img_dir, img_file)
        ann_src = os.path.join(manual_ann_dir, ann_file)

        if os.path.exists(img_src):
            shutil.copy(img_src, out_img_dir)
            shutil.copy(ann_src, out_lbl_dir)

print("Filtered dataset created!")
