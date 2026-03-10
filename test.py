def check_image_mask_consistency(images, masks):
    if len(images) != len(masks):
        raise ValueError("Görüntüler ve maskeler eşleşmiyor, farklı sayıda görsel ve maske var!")
    
    missing_masks = []
    for img_filename in os.listdir(images):
        corresponding_mask = img_filename.replace("image", "mask")  # Varsayımsal eşleşme
        mask_path = os.path.join(masks, corresponding_mask)
        if not os.path.exists(mask_path):
            missing_masks.append(img_filename)
    
    if missing_masks:
        print("Eksik Maskeler:", missing_masks)
    else:
        print("Tüm görsellerin karşılık gelen maskeleri var.")

# Yüklediğiniz görüntülerin ve maskelerin tutarlılığını kontrol et
check_image_mask_consistency(images, masks)
