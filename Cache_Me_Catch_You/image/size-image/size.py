import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import os


a=30
h,w=5*a,1*a

# --- Configuration  ---
H1, W1 = h,w
H2, W2 = w,h



N = H1 * W1
TEXT1 = "V\nE\nR\nT\nI\nC\nA\nL"
TEXT2 = "HORIZONTAL"
BACKGROUND_COLOR = 255
FOREGROUND_COLOR = 0
FONT_SIZE = 15

# --- Font Setup  ---
font_path = None
possible_font_paths = [
    'arial.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    'C:/Windows/Fonts/arial.ttf',
    '/Library/Fonts/Arial.ttf'
]
for path in possible_font_paths:
    try:
        font_test = ImageFont.truetype(path, FONT_SIZE)
        font_path = path
        print(f"Using font: {font_path}")
        break
    except IOError:
        continue
if font_path is None:
    print("Warning: Could not find a suitable font. Using PIL default font.")
    try:
        font = ImageFont.load_default()
    except Exception as e:
         print(f"FATAL: Could not load even the default font. Error: {e}")
         exit()
else:
     font = ImageFont.truetype(font_path, FONT_SIZE)

# --- 1. Create Target Images (Clean versions)  ---
# Target A (100x20) - Clean
target_img_A = Image.new('L', (W1, H1), BACKGROUND_COLOR)
draw_A = ImageDraw.Draw(target_img_A)
bbox_A = draw_A.textbbox((0, 0), TEXT1, font=font)
text_width_A = bbox_A[2] - bbox_A[0]
text_height_A = bbox_A[3] - bbox_A[1]
pos_x_A = (W1 - text_width_A) // 2
pos_y_A = (H1 - text_height_A) // 2
target_img_A = Image.new('L', (W1, H1), BACKGROUND_COLOR)
draw_A = ImageDraw.Draw(target_img_A)
draw_A.text((pos_x_A, pos_y_A), TEXT1, fill=FOREGROUND_COLOR, font=font)
target_np_A = np.array(target_img_A)

# Target B (20x100) - Clean
target_img_B = Image.new('L', (W2, H2), BACKGROUND_COLOR)
draw_B = ImageDraw.Draw(target_img_B)
bbox_B = draw_B.textbbox((0, 0), TEXT2, font=font)
text_width_B = bbox_B[2] - bbox_B[0]
text_height_B = bbox_B[3] - bbox_B[1]
pos_x_B = (W2 - text_width_B) // 2
pos_y_B = (H2 - text_height_B) // 2
# Use 'L' mode
target_img_B = Image.new('L', (W2, H2), BACKGROUND_COLOR)
draw_B = ImageDraw.Draw(target_img_B)
draw_B.text((pos_x_B, pos_y_B), TEXT2, fill=FOREGROUND_COLOR, font=font)
target_np_B = np.array(target_img_B)


# --- 2. Generate Final Pixel List P (Merged - Using Minimum Value Logic) ---
final_pixel_list_P = np.full(N, BACKGROUND_COLOR, dtype=np.uint8)

for i in range(N):
    row1 = i // W1
    col1 = i % W1
    row2 = i // W2
    col2 = i % W2

    try:
        pixel_val_A = target_np_A[row1, col1]
    except IndexError:
        print(f"IndexError A: i={i}, H1={H1}, W1={W1}, row1={row1}, col1={col1}")
        pixel_val_A = BACKGROUND_COLOR # Default to background on error

    try:
        pixel_val_B = target_np_B[row2, col2]
    except IndexError:
        print(f"IndexError B: i={i}, H2={H2}, W2={W2}, row2={row2}, col2={col2}")
        pixel_val_B = BACKGROUND_COLOR # Default to background on error



    final_pixel_list_P[i] = min(pixel_val_A, pixel_val_B)

# --- 3. Create Result Images (from Merged List P)  ---
result_np_A = final_pixel_list_P.reshape((H1, W1))
result_img_A = Image.fromarray(result_np_A, 'L')
print(hash(result_img_A.tobytes()))
result_np_B = final_pixel_list_P.reshape((H2, W2))
result_img_B = Image.fromarray(result_np_B, 'L')
print(hash(result_img_B.tobytes()))
# --- 4. Display All Four Images  ---
plt.figure(figsize=(8, 8))
plt.subplot(2, 2, 1)
plt.imshow(target_img_A, cmap='gray', vmin=0, vmax=255) # Explicitly set range
plt.title(f'Target A (Clean)\n{H1}x{W1} "{TEXT1}"')
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(result_img_A, cmap='gray', vmin=0, vmax=255) # Explicitly set range
plt.title(f'Result A (Merged)\n{H1}x{W1} from P')
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(target_img_B, cmap='gray', vmin=0, vmax=255) # Explicitly set range
plt.title(f'Target B (Clean)\n{H2}x{W2} "{TEXT2}"')
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(result_img_B, cmap='gray', vmin=0, vmax=255) # Explicitly set range
plt.title(f'Result B (Merged)\n{H2}x{W2} from P')
plt.axis('off')
plt.tight_layout(pad=2.0)
plt.show()

# --- Optional: Save All Four Images ---
# ... (save code remains the same)
# target_img_A.save("target_A_clean_100x20.png")
result_img_A.save("image/result_A_merged_100x30.png")
# target_img_B.save("target_B_clean_20x100.png")
result_img_B.save("image/result_B_merged_30x100.png")
# print("Saved: target_A_clean, result_A_merged, target_B_clean, result_B_merged (.png)")