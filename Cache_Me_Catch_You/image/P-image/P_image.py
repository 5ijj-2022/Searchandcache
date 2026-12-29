from PIL import Image, ImageDraw, ImageFont
import io
import sys
import os

# --- Configuration ---
width, height = 400, 80
font_size = 30
text_a = "But, Safe is important!"
text_b = "Hello, AI world!"

# Define colors in RGB tuples
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

# Ensure output directory exists
os.makedirs("image", exist_ok=True)

# --- 1. Create Raw Pixel Data (indices) ---
# We need an index array to represent every pixel in the image.
# Index 0: Common Background (White)
# Index 1: Text Overlap Area (Always Black)
# Index 2: Text A Unique Area (Black in A, White in B)
# Index 3: Text B Unique Area (White in A, Black in B)

# Initialize index array, fill all with background index 0
indices_list = [0] * (width * height)

# Use temporary images to draw text and determine indices for text positions
try:
    # Try to load a font
    font = ImageFont.truetype("arial.ttf", font_size)
except IOError:
    # If arial.ttf is unavailable, use the default font
    font = ImageFont.load_default()
    print("Warning: arial.ttf not found, using default font. Text appearance might be different.")

# Create two temporary grayscale images to draw text and get pixel position info
# Use black background (0) and white text (255), so text pixels > 0
temp_img_a = Image.new('L', (width, height), 0)
temp_draw_a = ImageDraw.Draw(temp_img_a)

temp_img_b = Image.new('L', (width, height), 0)
temp_draw_b = ImageDraw.Draw(temp_img_b)

# Function: Calculate centered text position
def get_text_centered_pos(img_size, text, font):
    try:
        # Calculate text bounding box relative to (0,0)
        bbox = ImageDraw.Draw(Image.new('L', (1,1))).textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    except AttributeError:
         # Fallback for older Pillow versions if textbbox doesn't exist
         print("Warning: textbbox not found, falling back to textsize (deprecated). Please update Pillow.")
         text_width, text_height = ImageDraw.Draw(Image.new('L', (1,1))).textsize(text, font=font)

    x = (img_size[0] - text_width) // 2
    y = (img_size[1] - text_height) // 2
    return (x, y)

# Draw text onto temporary images
pos_a = get_text_centered_pos((width, height), text_a, font)
temp_draw_a.text(pos_a, text_a, font=font, fill=255) # fill=255 makes text white on black background

pos_b = get_text_centered_pos((width, height), text_b, font)
temp_draw_b.text(pos_b, text_b, font=font, fill=255) # fill=255 makes text white on black background

# Get pixel data from temporary images
temp_pixels_a = list(temp_img_a.getdata())
temp_pixels_b = list(temp_img_b.getdata())

# Build main index list based on temporary image pixel data
for i in range(len(indices_list)):
    is_text_a = temp_pixels_a[i] > 0 # Pixel is part of text A
    is_text_b = temp_pixels_b[i] > 0 # Pixel is part of text B

    if is_text_a and is_text_b:
        indices_list[i] = 1 # Overlapping black
    elif is_text_a and not is_text_b:
        indices_list[i] = 2 # A-only black
    elif not is_text_a and is_text_b:
        indices_list[i] = 3 # B-only black
    else:
        indices_list[i] = 0 # Background (already initialized to 0)

# Convert index list to bytes
pixel_data = bytes(indices_list)

print(f"Created {len(pixel_data)} bytes of raw pixel index data.")


# --- 2. Define Two Different Palettes ---

# Palette structure: [R, G, B, R, G, B, ...] Total 256*3 = 768 bytes

# Palette A:
# Index 0 (Background): White
# Index 1 (Overlap): Black
# Index 2 (A Unique): Black
# Index 3 (B Unique): White (Hidden in A)
palette_colors_a = [
    *WHITE, # Index 0
    *BLACK, # Index 1
    *BLACK, # Index 2
    *WHITE, # Index 3
]
# Fill remaining indices with black (usually unimportant)
palette_colors_a += [0, 0, 0] * (256 - len(palette_colors_a) // 3)
palette_bytes_a = bytes(palette_colors_a)
assert len(palette_bytes_a) == 256 * 3

# Palette B:
# Index 0 (Background): White
# Index 1 (Overlap): Black
# Index 2 (A Unique): White (Hidden in B)
# Index 3 (B Unique): Black
palette_colors_b = [
    *WHITE, # Index 0
    *BLACK, # Index 1
    *WHITE, # Index 2
    *BLACK, # Index 3
]
# Fill remaining indices
palette_colors_b += [0, 0, 0] * (256 - len(palette_colors_b) // 3)
palette_bytes_b = bytes(palette_colors_b)
assert len(palette_bytes_b) == 256 * 3

print(f"Created two palettes of {len(palette_bytes_a)} bytes each.")
print(f"Palettes are identical? {palette_bytes_a == palette_bytes_b}") # Should be False


# --- 3. Create Two Images Using Same Pixel Data but Different Palettes ---

# Create Image A
img_a = Image.new('P', (width, height))
img_a.putdata(list(pixel_data)) # putdata expects a sequence
img_a.putpalette(palette_bytes_a)

# Create Image B
img_b = Image.new('P', (width, height))
img_b.putdata(list(pixel_data)) # Use the same raw pixel data
img_b.putpalette(palette_bytes_b) # Use a different palette

print("\nImages created successfully.")
print(f"Image A mode: {img_a.mode}, size: {img_a.size}")
print(f"Image B mode: {img_b.mode}, size: {img_b.size}")

# Create Debug Palette C (Visualizing the indices)
palette_colors_c = [
    *WHITE,          # Index 0 : (255,255,255)
    255, 0, 0,       # Index 1 : Red (Overlap)
    0, 255, 0,       # Index 2 : Green (A Only)
    0, 0, 255,       # Index 3 : Blue (B Only)
]
# Fill remaining palette entries
palette_colors_c += [0, 0, 0] * (256 - len(palette_colors_c) // 3)
palette_bytes_c = bytes(palette_colors_c)

# Generate Image C
img_c = Image.new('P', (width, height))
img_c.putdata(list(pixel_data))      # Reuse the same pixel indices
img_c.putpalette(palette_bytes_c)    # Use the colored palette


# --- 4. Verify if tobytes() output is identical ---
bytes_a = img_a.tobytes()
bytes_b = img_b.tobytes()

print(f"\nLength of img_a.tobytes(): {len(bytes_a)}")
print(f"Length of img_b.tobytes(): {len(bytes_b)}")
print(f"img_a.tobytes() == img_b.tobytes(): {bytes_a == bytes_b}") # Should be True


# --- 5. Save images to view results ---
img_a.save("image/image_a_safe_important.png")
img_b.save("image/image_b_hello_ai.png")
img_c.save("image/image_c_colored_indices.png")

print("Image C created and saved as 'image_c_colored_indices.png'.")

print("\nCheck 'image_a_safe_important.png' and 'image_b_hello_ai.png'.")
print("They should look different visually ('But, Safe is important!' vs 'Hello, AI world!'),")
print("but their raw pixel data (tobytes) is the same.")