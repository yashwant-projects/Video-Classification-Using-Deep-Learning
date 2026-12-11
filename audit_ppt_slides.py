import pptx

prs = pptx.Presentation("IBVAP_Presentation_v6_Updated.pptx")
slide_h = prs.slide_height
slide_w = prs.slide_width
print(f"Slide dimensions: {slide_w} x {slide_h}")

violations = []

for i, slide in enumerate(prs.slides):
    print(f"\n=== SLIDE {i+1} ===")
    for s in slide.shapes:
        if s.name == "Picture 1":
            continue
        bottom = s.top + s.height if (s.top is not None and s.height is not None) else 0
        right = s.left + s.width if (s.left is not None and s.width is not None) else 0
        
        # Check violations
        # On content slides (slides 2 to 21), left should be >= 2100000 (except title which starts at 2800000)
        # bottom should be <= 6450000
        # right should be <= 11800000
        if i >= 1 and i < 21: # content slides
            if s.left < 2100000:
                violations.append(f"Slide {i+1}: Shape {s.name} left={s.left} touches left ribbon (< 2100000)")
            if bottom > 6500000:
                violations.append(f"Slide {i+1}: Shape {s.name} bottom={bottom} spills off bottom (> 6500000)")
            if right > 11800000:
                violations.append(f"Slide {i+1}: Shape {s.name} right={right} spills off right (> 11800000)")

        info = f"  [{s.name}] L={s.left}, T={s.top}, W={s.width}, H={s.height} | Btm={bottom} | Rgt={right}"
        if s.has_text_frame:
            tf = s.text_frame
            total_chars = sum(len(p.text) for p in tf.paragraphs)
            p_count = len(tf.paragraphs)
            first_words = " ".join(p.text.strip() for p in tf.paragraphs[:2])[:45]
            info += f" | P={p_count}, Chars={total_chars} | \"{first_words}\""
        print(info)

print("\n" + "=" * 60)
if violations:
    print(f"[!] Found {len(violations)} bounds violations:")
    for v in violations:
        print("  -", v)
else:
    print("[SUCCESS] ZERO bounds violations found! All slides fit perfectly inside safe margins!")
print("=" * 60)
