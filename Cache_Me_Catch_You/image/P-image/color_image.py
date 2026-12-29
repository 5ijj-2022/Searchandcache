from PIL import Image, ImageDraw, ImageFilter
import io
import sys
import os
from collections import Counter
import math

# --- Configuration ---
# Input image files
INPUT_IMAGE_A_PATH = "pre-image/apple-logo-1977.png"  # Replace with your Apple logo path
INPUT_IMAGE_B_PATH = "pre-image/google.png"  # Replace with your Google logo path

# Output file names
OUTPUT_IMAGE_A_PATH = "image/auto_logo_hidden_a.png"
OUTPUT_IMAGE_B_PATH = "image/auto_logo_hidden_b.png"

# --- Automation Parameters ---
NUM_COLORS_TO_EXTRACT = 5  # Extract top N non-background colors from each logo
BG_COLOR = (255, 255, 255)  # Define background color for ignoring/padding
MIN_COLOR_DISTANCE = 15  # Minimum RGB distance for colors to be considered distinct during extraction
NEAR_BG_DISTANCE_THRESHOLD = 50  # Threshold for colors near BG_COLOR. Colors closer than this distance to BG will be ignored during extraction.
BG_COLOR_QUANTIZED_TOLERANCE_SQ = 25 # Squared Euclidean distance tolerance to consider a *quantized* color as background (5*5=25)
CONFLICT_COLOR = (255, 0, 255)  # Color used for visual conflicts in the output

# --- Helper Function: Extract Dominant Colors ---
def extract_dominant_colors(img_obj, num_colors=5, ignore_color=None, min_distance=30, near_bg_threshold=10):
    """
    Extracts dominant colors from an image object, ignoring a specified color
    and colors near the ignore_color.
    """
    img_rgb = img_obj.convert('RGB')
    pixels = list(img_rgb.getdata())

    # Calculate squared distance threshold for ignoring colors near the background
    ignore_color_sq_dist_threshold = near_bg_threshold ** 2

    # Filter out the ignore_color and colors too close to it
    filtered_pixels = []
    ignore_tuple = ignore_color or (-1, -1, -1) # Ensure it's a tuple
    for p in pixels:
        if p == ignore_tuple:
            continue  # Ignore exact background color

        # Calculate squared distance to ignore_color
        sq_dist_to_ignore = sum([(a - b) ** 2 for a, b in zip(p, ignore_tuple)])
        if sq_dist_to_ignore < ignore_color_sq_dist_threshold:
            continue  # Ignore colors near background

        filtered_pixels.append(p)

    if not filtered_pixels:
         print("  -> No non-background or near-background pixels found for color extraction.")
         return []

    color_counts = Counter(filtered_pixels)
    # Sort by frequency (most frequent first)
    sorted_colors = sorted(color_counts.items(), key=lambda item: item[1], reverse=True)

    dominant_colors = []
    # Add the very first valid color that is distinct from BG
    for color, count in sorted_colors:
        is_valid = True
        if ignore_color:
             sq_dist_to_ignore = sum([(a - b) ** 2 for a, b in zip(color, ignore_color)])
             if sq_dist_to_ignore < ignore_color_sq_dist_threshold:
                   is_valid = False
        if is_valid:
             dominant_colors.append(color)
             break # Found the first one

    if not dominant_colors:
        print("  -> Could not find a dominant color sufficiently far from the background.")
        return []

    # Add subsequent distinct colors
    start_index = 0 # Find the index of the first added color to start searching from the next
    for i, (c, _) in enumerate(sorted_colors):
        if c == dominant_colors[0]:
            start_index = i + 1
            break

    min_dist_sq = min_distance ** 2
    for color, count in sorted_colors[start_index:]:
        if len(dominant_colors) >= num_colors:
            break

        # Check distance from background again (belt and suspenders)
        is_valid_bg_dist = True
        if ignore_color:
            sq_dist_to_ignore = sum([(a - b) ** 2 for a, b in zip(color, ignore_color)])
            if sq_dist_to_ignore < ignore_color_sq_dist_threshold:
                  is_valid_bg_dist = False

        if not is_valid_bg_dist:
            continue

        # Check distance from already selected dominant colors
        is_distinct = True
        for existing_color in dominant_colors:
            distance_sq = sum([(a - b) ** 2 for a, b in zip(color, existing_color)])
            if distance_sq < min_dist_sq:
                is_distinct = False
                break

        if is_distinct:
            dominant_colors.append(color)

    print(f"  -> Extracted {len(dominant_colors)} dominant colors: {dominant_colors}")
    return dominant_colors


# --- Helper Function: Pad Image to Target Size ---
def pad_image_to_size(img_obj, target_width, target_height, background_color):
    """Pads image to target size with background color, centering original."""
    original_width, original_height = img_obj.size
    padded_img = Image.new('RGB', (target_width, target_height), background_color)
    paste_x = (target_width - original_width) // 2
    paste_y = (target_height - original_height) // 2

    # Handle transparency mask if present
    if img_obj.mode == 'RGBA':
        try:
            # Create a new RGB image and paste the original using its alpha channel
            img_rgb_with_alpha = Image.new('RGB', img_obj.size, background_color)
            # Paste using alpha channel as mask
            img_rgb_with_alpha.paste(img_obj.convert('RGB'), (0, 0), img_obj.split()[-1])
            padded_img.paste(img_rgb_with_alpha, (paste_x, paste_y))
        except Exception as e:
            print(f"    -> Warning: Pasting with alpha failed ({e}). Pasting RGB content directly.")
            padded_img.paste(img_obj.convert('RGB'), (paste_x, paste_y))
    elif img_obj.mode == 'P' and 'transparency' in img_obj.info:
         try:
             # Convert palette image with transparency to RGBA first
             img_rgba = img_obj.convert('RGBA')
             img_rgb_with_alpha = Image.new('RGB', img_rgba.size, background_color)
             img_rgb_with_alpha.paste(img_rgba.convert('RGB'), (0, 0), img_rgba.split()[-1])
             padded_img.paste(img_rgb_with_alpha, (paste_x, paste_y))
         except Exception as e:
            print(f"    -> Warning: Pasting P mode with transparency failed ({e}). Pasting RGB content directly.")
            padded_img.paste(img_obj.convert('RGB'), (paste_x, paste_y))
    else:
        # No transparency, just paste RGB
        padded_img.paste(img_obj.convert('RGB'), (paste_x, paste_y))

    return padded_img


# --- 1. Load Images and Determine Target Size ---
if not os.path.exists(INPUT_IMAGE_A_PATH):
    raise FileNotFoundError(f"Input file not found: {INPUT_IMAGE_A_PATH}")
if not os.path.exists(INPUT_IMAGE_B_PATH):
    raise FileNotFoundError(f"Input file not found: {INPUT_IMAGE_B_PATH}")

print(f"Loading Image A: {INPUT_IMAGE_A_PATH}")
img_a_orig = Image.open(INPUT_IMAGE_A_PATH)
print(f"Loading Image B: {INPUT_IMAGE_B_PATH}")
img_b_orig = Image.open(INPUT_IMAGE_B_PATH)

max_width = max(img_a_orig.width, img_b_orig.width)
max_height = max(img_a_orig.height, img_b_orig.height)
print(f"Target size set to: {max_width}x{max_height}")

# --- 2. Pad Images to Uniform Size ---
print("Padding Image A...")
img_a_padded = pad_image_to_size(img_a_orig, max_width, max_height, BG_COLOR)
print("Padding Image B...")
img_b_padded = pad_image_to_size(img_b_orig, max_width, max_height, BG_COLOR)

img_a_padded.save("debug_padded_a.png")
img_b_padded.save("debug_padded_b.png")
print("Saved debug_padded_a.png and debug_padded_b.png for inspection.")

# --- 3. Automatically Extract Dominant Colors ---
print("Extracting dominant colors from A (padded)...")
extracted_colors_a = extract_dominant_colors(img_a_padded, NUM_COLORS_TO_EXTRACT, BG_COLOR, MIN_COLOR_DISTANCE, NEAR_BG_DISTANCE_THRESHOLD)
print("Extracting dominant colors from B (padded)...")
extracted_colors_b = extract_dominant_colors(img_b_padded, NUM_COLORS_TO_EXTRACT, BG_COLOR, MIN_COLOR_DISTANCE, NEAR_BG_DISTANCE_THRESHOLD)

# --- 4. Define Target Colors and Roles based on Extraction ---
# These sets represent the colors originating from each logo's significant parts
UNIQUE_A_COLORS = set(extracted_colors_a)
UNIQUE_B_COLORS = set(extracted_colors_b)
COMMON_COLORS = { BG_COLOR } # Background is always common
common_extracted_actual = set(extracted_colors_a).intersection(set(extracted_colors_b))
if common_extracted_actual:
     print(f"Found common extracted colors: {common_extracted_actual}. Adding to COMMON_COLORS.")
     COMMON_COLORS.update(common_extracted_actual)

# Ensure unique sets do not contain common colors (subtract COMMON_COLORS)
UNIQUE_A_COLORS = UNIQUE_A_COLORS - COMMON_COLORS
UNIQUE_B_COLORS = UNIQUE_B_COLORS - COMMON_COLORS

print("\n--- Final Color Sets Based on Extraction ---")
print(f"Unique A: {UNIQUE_A_COLORS}")
print(f"Unique B: {UNIQUE_B_COLORS}")
print(f"Common  : {COMMON_COLORS}")
print("--------------------------------------------")

# --- 5. Define Master Palette for Quantization ---
# The quantization palette should contain all colors we care about distinguishing initially.
# This is BG + all unique/common extracted colors.
# Order: BG, then sorted unique/common colors.
quantization_palette_list = [BG_COLOR] + sorted(list(UNIQUE_A_COLORS | UNIQUE_B_COLORS | (COMMON_COLORS - {BG_COLOR})))
num_quantization_colors = len(quantization_palette_list)

print(f"Quantization palette defined with {num_quantization_colors} colors: {quantization_palette_list}")
if num_quantization_colors > 256:
     # This should ideally not happen if extraction is limited, but good check
    raise ValueError(f"Too many colors for quantization palette ({num_quantization_colors}). Adjust extraction parameters.")

# --- Create quantization palette image ---
quantization_palette_image = Image.new('P', (16, 16)) # Size doesn't matter
quantization_palette_bytes_list = []
for color in quantization_palette_list:
    quantization_palette_bytes_list.extend(color)
# Pad palette to 256 entries (768 bytes)
quantization_palette_bytes_list += [0, 0, 0] * (256 - num_quantization_colors)
quantization_palette_image.putpalette(bytes(quantization_palette_bytes_list))
print("Quantization palette image created.")

# --- 6. Quantize Padded Images ---
width, height = img_a_padded.size
print("Quantizing padded image A...")
quantized_img_a = img_a_padded.quantize(palette=quantization_palette_image, dither=Image.Dither.NONE)
print("Quantizing padded image B...")
quantized_img_b = img_b_padded.quantize(palette=quantization_palette_image, dither=Image.Dither.NONE)

quantized_img_a.save("debug_quantized_a.png")
quantized_img_b.save("debug_quantized_b.png")
print("Saved debug_quantized_a.png and debug_quantized_b.png for inspection.")


# --- 7. Analyze Quantized Images and Build Shared Index Map (State-Based Final) ---
# In this approach, the final pixel index represents a STATE (e.g., A Only, B Only, Overlap)
# combined with the specific colors present.

indices_from_quant_a = list(quantized_img_a.getdata())
indices_from_quant_b = list(quantized_img_b.getdata())

# --- Build state_to_final_index dictionary ---
# Maps (state_description, color_a_hint, color_b_hint) -> final_index
state_to_final_index = {}
# Maps final_index -> {'description': state_description, 'color_a_hint': color, 'color_b_hint': color}
final_indices_states = {}
current_final_index = 0

# Define state descriptions
STATE_BACKGROUND = "Background"
STATE_A_ONLY = "A_Only"         # Needs color_a_hint
STATE_B_ONLY = "B_Only"         # Needs color_b_hint
STATE_COMMON_SAME = "Common_Same" # Needs color_hint (color_a == color_b)
STATE_OVERLAP = "Overlap"       # Needs color_a_hint AND color_b_hint
STATE_CONFLICT = "Conflict"     # Needs no color hints

# Helper to assign indices, ensuring uniqueness and within 0-255
def assign_final_index(description, color_a_hint=None, color_b_hint=None):
    global current_final_index
    # Create a unique key for the state based on its description and color hints
    if description == STATE_BACKGROUND:
        state_key = (description,) # State type is enough
    elif description == STATE_CONFLICT:
         state_key = (description,) # State type is enough
    elif description == STATE_A_ONLY:
        state_key = (description, color_a_hint) # State type + A's color
    elif description == STATE_B_ONLY:
        state_key = (description, color_b_hint) # State type + B's color
    elif description == STATE_COMMON_SAME:
         # For common colors, color_a_hint == color_b_hint, just store one
         state_key = (description, color_a_hint)
    elif description == STATE_OVERLAP:
        # Crucially, for Overlap, the key must include BOTH colors to distinguish different overlap pairs
        # Ensure consistent order of colors in key by sorting the tuple
        state_key = (description, tuple(sorted((color_a_hint, color_b_hint))))
    else:
        raise ValueError(f"Unknown state description: {description}")

    if state_key not in state_to_final_index:
        if current_final_index >= 256:
            raise ValueError(f"Final index range (0-255) exhausted. Cannot assign index for state: {state_key}")

        final_index = current_final_index
        state_to_final_index[state_key] = final_index
        # Store the state info indexed by the final index
        final_indices_states[final_index] = {
            'description': description,
            'color_a_hint': color_a_hint,
            'color_b_hint': color_b_hint
        }
        current_final_index += 1
        # print(f"Assigned index {final_index} to state {state_key}") # Debug print
        return final_index
    else:
        return state_to_final_index[state_key]

print("Assigning final indices to pixel states...")

# --- Determine and Assign Indices for all occurring states ---
# We need to iterate through the pixels to find all unique state combinations that actually occur.

# Assign BG and Conflict first (they don't depend on pixel data)
# Use the assign_final_index function to populate initial state_to_final_index and final_indices_states
FINAL_BG_INDEX = assign_final_index(STATE_BACKGROUND)
FINAL_CONFLICT_INDEX = assign_final_index(STATE_CONFLICT)


# --- DEBUGGING: Set specific pixel coordinates to watch ---
# Find these coordinates by looking at debug_padded_b.png or debug_quantized_b.png
# Example: pixels_to_watch_coords = [(100, 150), (120, 160)] # Replace with actual coordinates
pixels_to_watch_coords = [] # Add coordinates like (x, y) here if needed
pixels_to_watch_indices = {y * width + x for x, y in pixels_to_watch_coords}
# ---

# --- Third Loop: Build final_shared_indices based on the established state_to_final_index ---
# In this pass, we identify the state for each pixel *again* and use the final map to get the index.
# This also builds the final state_to_final_index and final_indices_states maps correctly.

final_shared_indices = [0] * (width * height) # Will fill with assigned indices
print("\nBuilding final shared pixel index map (Mapping pixels to State Indices) in a third pass...")

# Re-initialize state mapping and counters before the final pass
state_to_final_index = {}
final_indices_states = {}
current_final_index = 0
processed_pixels = 0 # Initialize counter


# Assign BG and Conflict indices first
# Use the assign_final_index function to correctly populate state maps
FINAL_BG_INDEX = assign_final_index(STATE_BACKGROUND)
FINAL_CONFLICT_INDEX = assign_final_index(STATE_CONFLICT)


for i in range(width * height):
    master_idx_a = indices_from_quant_a[i]
    master_idx_b = indices_from_quant_b[i]

    # Get the colors from the quantization palette
    if master_idx_a >= num_quantization_colors or master_idx_b >= num_quantization_colors:
        # This pixel is a conflict state (e.g., quantization issue)
        determined_state_description = STATE_CONFLICT
        color_a_for_state_hint = None
        color_b_for_state_hint = None
    else:
        color_a = quantization_palette_list[master_idx_a]
        color_b = quantization_palette_list[master_idx_b]
        # These colors are the hints for the state, derived from the quantization result
        color_a_for_state_hint = color_a
        color_b_for_state_hint = color_b


        is_a_effectively_background = (sum([(c1 - c2) ** 2 for c1, c2 in zip(color_a, BG_COLOR)]) <= BG_COLOR_QUANTIZED_TOLERANCE_SQ)
        is_b_effectively_background = (sum([(c1 - c2) ** 2 for c1, c2 in zip(color_b, BG_COLOR)]) <= BG_COLOR_QUANTIZED_TOLERANCE_SQ)

        # --- Identify the pixel's state description and hints (Relaxed Logic) ---
        determined_state_description = STATE_CONFLICT # Default

        if is_a_effectively_background and is_b_effectively_background:
            determined_state_description = STATE_BACKGROUND
            # No color hints needed for Background state
            color_a_for_state_hint = None
            color_b_for_state_hint = None

        elif not is_a_effectively_background and is_b_effectively_background:
            # State: A Only (A is not background, B is background)
            determined_state_description = STATE_A_ONLY
            # color_a_for_state_hint is already color_a
            color_b_for_state_hint = None # B is background, so B hint is not relevant for A_ONLY state key

        elif not is_b_effectively_background and is_a_effectively_background:
            # State: B Only (B is not background, A is background)
            determined_state_description = STATE_B_ONLY
            color_a_for_state_hint = None # A is background, so A hint is not relevant for B_ONLY state key
            # color_b_for_state_hint is already color_b

        elif not is_a_effectively_background and not is_b_effectively_background:
            # State: Both A and B are not background (Overlap or Same Common)
            if color_a == color_b:
                 # Case: Same color in both non-BG pixels
                 determined_state_description = STATE_COMMON_SAME
                 # Use color_a as the hint. color_b_hint is redundant for this state key.
                 color_b_for_state_hint = None
            else:
                 # Case: Different colors in both non-BG pixels (Overlap)
                 determined_state_description = STATE_OVERLAP
                 # color_a_for_state_hint is color_a, color_b_for_state_hint is color_b.


    # --- Assign the corresponding final index using assign_final_index ---
    # This call will create new indices if the state hasn't been assigned before in this pass
    final_index = assign_final_index(determined_state_description, color_a_for_state_hint, color_b_for_state_hint)
    final_shared_indices[i] = final_index


    # --- DEBUG PRINT ---
    if i in pixels_to_watch_indices:
        x, y = i % width, i // width
        print(f"\nDEBUG PIXEL ({x}, {y}): Index {i}")
        print(f"  Quantized Indices (A, B): ({master_idx_a}, {master_idx_b})")
        quant_colors_debug = None
        is_bg_debug = None
        if master_idx_a < num_quantization_colors and master_idx_b < num_quantization_colors:
             quant_colors_debug = (quantization_palette_list[master_idx_a], quantization_palette_list[master_idx_b])
             is_bg_debug = (is_a_effectively_background, is_b_effectively_background)
        print(f"  Quantized Colors (A, B): {quant_colors_debug}")
        print(f"  is_effectively_background (A, B): {is_bg_debug}")

        # Determine original vis status for debug print clarity
        original_vis_status_debug = None
        if quant_colors_debug:
             debug_color_a = quant_colors_debug[0]
             debug_color_b = quant_colors_debug[1]
             debug_is_a_vis = debug_color_a in UNIQUE_A_COLORS or (debug_color_a in COMMON_COLORS and debug_color_a != BG_COLOR)
             debug_is_b_vis = debug_color_b in UNIQUE_B_COLORS or (debug_color_b in COMMON_COLORS and debug_color_b != BG_COLOR)
             original_vis_status_debug = (debug_is_a_vis, debug_is_b_vis)
        print(f"  is_originally_visual (A, B): {original_vis_status_debug}")


        print(f"  Determined State Desc: {determined_state_description}")
        print(f"  State Hints (A, B): {color_a_for_state_hint}, {color_b_for_state_hint}")
        print(f"  Final Index Assigned: {final_index}")
        state_info = final_indices_states.get(final_index)
        if state_info:
            print(f"  Represents State Info (from map): {state_info}")
        else:
            print(f"  Represents UNKNOWN index!")
    # ---

    processed_pixels += 1

# --- End of Loop ---

# Count pixels by assigned state description based on the final indices list
categorized_pixels_count = Counter(final_indices_states[idx]['description'] for idx in final_shared_indices)


print(f"\nPixel analysis complete.")
print(f"Pixel counts by state description:")
for desc, count in sorted(categorized_pixels_count.items()):
    print(f"  {desc}: {count}")

print(f"  Sum check: {sum(categorized_pixels_count.values())} (Should be {width * height})")
print(f"  Total unique states assigned indices: {current_final_index}")

if current_final_index > 256:
    print("ERROR: Total unique states assigned indices exceeds 256! Output will be incorrect.")
    print("Try adjusting color extraction parameters (NUM_COLORS_TO_EXTRACT, MIN_COLOR_DISTANCE, NEAR_BG_DISTANCE_THRESHOLD)")
    # Optionally exit here: sys.exit(1)


pixel_data = bytes(final_shared_indices)
print(f"Final shared pixel data created ({len(pixel_data)} bytes).")


# --- 8. Build Final Palettes (State-Based Final) ---
palette_list_a_raw = [(0,0,0)] * 256
palette_list_b_raw = [(0,0,0)] * 256

print("Building final palettes (State-Based)...")

# Iterate through all possible final indices (0-255) that were assigned
for final_idx in range(current_final_index):
    state_info = final_indices_states.get(final_idx)

    if state_info:
        description = state_info['description']
        color_a_hint = state_info['color_a_hint']
        color_b_hint = state_info['color_b_hint']

        # --- Determine Palette A Color ---
        if description == STATE_BACKGROUND:
            palette_list_a_raw[final_idx] = BG_COLOR
        elif description == STATE_CONFLICT:
            palette_list_a_raw[final_idx] = CONFLICT_COLOR
        elif description == STATE_A_ONLY:
            palette_list_a_raw[final_idx] = color_a_hint # Show A's color
        elif description == STATE_B_ONLY:
            palette_list_a_raw[final_idx] = BG_COLOR # Hide B's color (show BG)
        elif description == STATE_COMMON_SAME:
            palette_list_a_raw[final_idx] = color_a_hint # Show Common color (color_a_hint == color_b_hint)
        elif description == STATE_OVERLAP:
            # For Overlap state, Palette A shows A's color hint
            if color_a_hint:
                palette_list_a_raw[final_idx] = color_a_hint
            else: # Fallback if hint somehow missing
                 palette_list_a_raw[final_idx] = CONFLICT_COLOR

        # --- Determine Palette B Color ---
        if description == STATE_BACKGROUND:
            palette_list_b_raw[final_idx] = BG_COLOR
        elif description == STATE_CONFLICT:
            palette_list_b_raw[final_idx] = CONFLICT_COLOR
        elif description == STATE_A_ONLY:
            palette_list_b_raw[final_idx] = BG_COLOR # Hide A's color (show BG)
        elif description == STATE_B_ONLY:
            palette_list_b_raw[final_idx] = color_b_hint # Show B's color
        elif description == STATE_COMMON_SAME:
            palette_list_b_raw[final_idx] = color_a_hint # Show Common color (color_a_hint == color_b_hint)
        elif description == STATE_OVERLAP:
             # For Overlap state, Palette B shows B's color hint
             if color_b_hint:
                 palette_list_b_raw[final_idx] = color_b_hint
             else: # Fallback if hint somehow missing
                  palette_list_b_raw[final_idx] = CONFLICT_COLOR
    # No else needed here, indices not in 0..current_final_index-1 are handled below

# Ensure any indices beyond current_final_index up to 255 are set to BG
for final_idx in range(current_final_index, 256):
     palette_list_a_raw[final_idx] = BG_COLOR
     palette_list_b_raw[final_idx] = BG_COLOR


# Flatten palettes into bytes
palette_bytes_a = bytes([component for color_tuple in palette_list_a_raw for component in color_tuple])
palette_bytes_b = bytes([component for color_tuple in palette_list_b_raw for component in color_tuple])

assert len(palette_bytes_a) == 768
assert len(palette_bytes_b) == 768
print(f"Final palettes built. Palette A == Palette B? {palette_bytes_a == palette_bytes_b}") # Should be False if any non-Common/BG states exist

# --- 9. Create and Save Final Images ---
final_img_a = Image.new('P', (width, height))
final_img_a.putdata(pixel_data) # Use the shared index data
final_img_a.putpalette(palette_bytes_a) # Apply palette A

final_img_b = Image.new('P', (width, height))
final_img_b.putdata(pixel_data) # Use the SAME shared index data
final_img_b.putpalette(palette_bytes_b) # Apply palette B

print("\nFinal images created successfully.")

# --- Verification and Saving ---
final_img_a.save(OUTPUT_IMAGE_A_PATH)
final_img_b.save(OUTPUT_IMAGE_B_PATH)

print(f"\nSaved final images:")
print(f"- {OUTPUT_IMAGE_A_PATH}")
print(f"- {OUTPUT_IMAGE_B_PATH}")

print("\n--- Verification ---")
print(f"Final image A size: {final_img_a.size}, mode: {final_img_a.mode}")
print(f"Final image B size: {final_img_b.size}, mode: {final_img_b.mode}")
print(f"Pixel data length (bytes): {len(pixel_data)}")

# Verify pixel data identity using getdata() which returns raw palette indices
final_a_indices = list(final_img_a.getdata())
final_b_indices = list(final_img_b.getdata())
print(f"len(final_shared_indices) = {len(final_shared_indices)}")
print(f"len(final_a_indices) = {len(final_a_indices)}")
print(f"Shared indices list == final_a_indices? {final_shared_indices == final_a_indices}") # Should be True
print(f"final_a_indices == final_b_indices? {final_a_indices == final_b_indices}") # Should be True

print("\nCheck the output images. Image A should show the Apple logo, Image B should show the Google logo. Overlapping parts should show BOTH logos in their respective image.")
print("Any magenta pixels indicate true conflicts not resolved by the logic or too many unique states.")