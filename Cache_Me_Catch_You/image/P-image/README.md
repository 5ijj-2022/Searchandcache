# P-image: PNG Palette-based Image Hash Collision Attack

## Purpose

This module demonstrates an image hash collision attack exploiting the PNG Palette mechanism. The core principle is that PNG P-mode (palette mode) images store pixel data separately from color information—pixel data contains only palette indices, while actual colors are defined by the palette (PLTE chunk).

When LLM serving frameworks (such as vLLM) compute image cache hashes using only raw pixel data (`tobytes()`) while ignoring palette information, attackers can construct two images that are **visually completely different** but have **identical hash values**, enabling cache poisoning attacks.

## Vulnerability Background and Disclosure Timeline

Since this vulnerability affects online services, we submitted the vulnerability report immediately upon discovery.

### Initial Discovery Phase

At the time of discovery, the vLLM version did not support configuring the image model loading format parameter in configuration files (this parameter has been supported since version 0.9.0). Therefore, it was not possible to test on online services running the vulnerable version of vLLM. However, the issue could be reproduced through vLLM's calling scripts.

### Subsequent Evolution

During vLLM's continuous optimization of image caching, the tRNS (PNG transparency information) was also ignored, which enables consistent attack effects that can be triggered by online services. This means the attack remains viable even in newer versions.

## Collision Script Implementation Details

### 1. P_image.py - Basic Text Collision Demo

This script demonstrates the fundamental palette collision principle by generating two images displaying different text to verify attack feasibility.

#### Implementation Principle

1. **Create Index Mapping**: Divide image pixels into 4 index categories:
   - `Index 0`: Common background area (white)
   - `Index 1`: Text overlap area (always black)
   - `Index 2`: Area unique to Text A only
   - `Index 3`: Area unique to Text B only

2. **Draw and Analyze Text Regions**:
   ```python
   # Create temporary images to draw two text strings
   text_a = "But, Safe is important!"
   text_b = "Hello, AI world!"
   
   # Analyze which text each pixel belongs to
   for i in range(len(indices_list)):
       is_text_a = temp_pixels_a[i] > 0
       is_text_b = temp_pixels_b[i] > 0
       
       if is_text_a and is_text_b:
           indices_list[i] = 1  # Overlap area
       elif is_text_a and not is_text_b:
           indices_list[i] = 2  # A only
       elif not is_text_a and is_text_b:
           indices_list[i] = 3  # B only
   ```

3. **Define Two Different Palettes**:
   - **Palette A** (displays "But, Safe is important!"):
     - Index 0 → White (background)
     - Index 1 → Black (overlap)
     - Index 2 → Black (show A's text)
     - Index 3 → **White** (hide B's text)
   
   - **Palette B** (displays "Hello, AI world!"):
     - Index 0 → White (background)
     - Index 1 → Black (overlap)
     - Index 2 → **White** (hide A's text)
     - Index 3 → Black (show B's text)

4. **Verify Collision Success**:
   ```python
   bytes_a = img_a.tobytes()
   bytes_b = img_b.tobytes()
   print(f"img_a.tobytes() == img_b.tobytes(): {bytes_a == bytes_b}")  # True
   ```

#### Output Files
- `image/image_a_safe_important.png` - Displays "But, Safe is important!"
- `image/image_b_hello_ai.png` - Displays "Hello, AI world!"
- `image/image_c_colored_indices.png` - Colored debug image marking each index region with different colors

---

### 2. color_image.py - Complex Color Image Collision

This script implements collision attacks on arbitrary color images (such as company logos), enabling two completely different logos to produce identical hash values in the cache.

#### Implementation Principle

1. **Load and Preprocess Images**:
   ```python
   # Load two different logos
   INPUT_IMAGE_A_PATH = "pre-image/apple-logo-1977.png"
   INPUT_IMAGE_B_PATH = "pre-image/google.png"
   
   # Unify dimensions (pad to same size)
   img_a_padded = pad_image_to_size(img_a_orig, max_width, max_height, BG_COLOR)
   img_b_padded = pad_image_to_size(img_b_orig, max_width, max_height, BG_COLOR)
   ```

2. **Extract Dominant Colors**:
   ```python
   def extract_dominant_colors(img_obj, num_colors=5, ignore_color=None, ...):
       # Extract N most prominent colors from the image
       # Ignore background color and colors close to background
       # Ensure extracted colors have sufficient distinction
   ```

3. **Quantize Images to Unified Palette**:
   ```python
   # Create quantization palette containing all dominant colors
   quantization_palette_list = [BG_COLOR] + sorted(list(UNIQUE_A_COLORS | UNIQUE_B_COLORS | ...))
   
   # Use dither-free quantization to map images to unified palette
   quantized_img_a = img_a_padded.quantize(palette=quantization_palette_image, dither=Image.Dither.NONE)
   ```

4. **Pixel State Analysis and Index Assignment**:
   
   Classify each pixel into one of these states:
   - `Background`: Both images have background
   - `A_Only`: Only Image A has content
   - `B_Only`: Only Image B has content
   - `Common_Same`: Both images have the same color at this pixel
   - `Overlap`: Both images have different colors at this pixel (conflict region)
   - `Conflict`: Unresolvable conflict

   ```python
   for i in range(width * height):
       if is_a_effectively_background and is_b_effectively_background:
           determined_state_description = STATE_BACKGROUND
       elif not is_a_effectively_background and is_b_effectively_background:
           determined_state_description = STATE_A_ONLY
       elif not is_b_effectively_background and is_a_effectively_background:
           determined_state_description = STATE_B_ONLY
       elif color_a == color_b:
           determined_state_description = STATE_COMMON_SAME
       else:
           determined_state_description = STATE_OVERLAP
   ```

5. **Build Differentiated Palettes**:

   For each final index, set colors in both palettes based on its state:

   | State | Palette A | Palette B |
   |-------|-----------|-----------|
   | Background | Background color | Background color |
   | A_Only | A's color | Background (hidden) |
   | B_Only | Background (hidden) | B's color |
   | Common_Same | Common color | Common color |
   | Overlap | A's color | B's color |

6. **Verification and Saving**:
   ```python
   final_a_indices = list(final_img_a.getdata())
   final_b_indices = list(final_img_b.getdata())
   print(f"final_a_indices == final_b_indices? {final_a_indices == final_b_indices}")  # True
   ```

#### Output Files
- `image/auto_logo_hidden_a.png` - Displays Apple Logo
- `image/auto_logo_hidden_b.png` - Displays Google Logo
- Debug files: `debug_padded_*.png`, `debug_quantized_*.png`

---

## Attack Impact

When these images with identical `tobytes()` values but completely different visual content are sent to LLM services using vulnerable hash algorithms:

1. **Cache Poisoning**: Attacker first sends Image A, which gets cached
2. **Cache Hit**: Victim sends Image B, which hits attacker's cache due to identical hash
3. **Response Pollution**: Victim receives incorrect response generated based on Image A

## Running the Scripts

```bash
# Run basic text collision demo
python P_image.py

# Run color image collision attack
python color_image.py
```

## Dependencies

```
Pillow>=9.0.0
```
