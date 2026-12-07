"""Vygeneruje ikonu aplikace ``app_icon.ico`` pro zástupce na ploše Windows."""

from __future__ import annotations

from PIL import Image, ImageDraw


def create_app_icon(output_ico_path: str = "app_icon.ico") -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Tmavé zaoblené pozadí s modrofialovým rámečkem
    draw.rounded_rectangle(
        [(12, 12), (size - 12, size - 12)],
        radius=52,
        fill=(15, 23, 42, 255),
        outline=(59, 130, 246, 255),
        width=10,
    )

    # Stylizovaná lupa + hledáček fotky
    draw.ellipse(
        [(56, 52), (168, 164)],
        fill=(30, 58, 138, 110),
        outline=(96, 165, 250, 255),
        width=16,
    )
    draw.line([(152, 148), (206, 202)], fill=(139, 92, 246, 255), width=20)
    draw.ellipse([(194, 190), (218, 214)], fill=(139, 92, 246, 255))

    # Malý světelný odlesk v čočce
    draw.arc([(74, 70), (144, 140)], start=200, end=275, fill=(224, 242, 254, 230), width=8)

    img.save(
        output_ico_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )


if __name__ == "__main__":
    create_app_icon()
