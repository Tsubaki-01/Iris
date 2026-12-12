"""共享图片处理与文件副本保存；调用方提供明确的缓存目录。"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps

from ..exceptions import IrisImageError

MAX_IMAGE_DIMENSION = 2000
MAX_IMAGE_BYTES = 15 * 1024 * 1024 // 4
_MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
@dataclass(frozen=True, slots=True)
class ImageData:
    """一份确定编码及尺寸的图片字节。"""
    data: bytes
    mime_type: str
    width: int
    height: int
@dataclass(frozen=True, slots=True)
class PreparedImage:
    """原始字节与已满足模型处理策略的字节；无需变换时复用同一对象。"""
    original: ImageData
    model: ImageData
@dataclass(frozen=True, slots=True)
class SavedImageFile:
    """已完整关闭的图片文件及其实际格式、尺寸。"""
    path: Path
    mime_type: str
    width: int
    height: int
@dataclass(frozen=True, slots=True)
class SavedImage:
    """已保存的原图和模型版；无需变换时指向同一文件。"""
    original: SavedImageFile
    model: SavedImageFile

def prepare_image(data: bytes) -> PreparedImage:
    """一次解码并按固定策略准备静态 PNG、JPEG 或 WebP。"""
    try:
        with Image.open(BytesIO(data)) as decoded:
            image_format = decoded.format
            if image_format not in _MIME_TYPES or getattr(decoded, "n_frames", 1) != 1:
                raise IrisImageError("仅支持静态 PNG、JPEG 和 WebP 图片")
            decoded.load()
            original = ImageData(data, _MIME_TYPES[image_format], *decoded.size)
            needs_orientation = decoded.getexif().get(274) in {2, 3, 4, 5, 6, 7, 8}
            fits = max(decoded.size) <= MAX_IMAGE_DIMENSION and len(data) <= MAX_IMAGE_BYTES
            if fits and not needs_orientation:
                return PreparedImage(original, original)
            alpha = "A" in decoded.getbands() or "transparency" in decoded.info
            formats: list[tuple[str, int | None]] = []
            if image_format == "PNG" or alpha:
                formats.append(("PNG", None))
            if not alpha:
                formats.extend(("JPEG", q) for q in (85, 70, 50, 30))
            with (ImageOps.exif_transpose(decoded) as oriented,
                  oriented.convert("RGBA" if alpha else "RGB") as pixels):
                scale = min(1.0, MAX_IMAGE_DIMENSION / max(pixels.size))
                for divisor in (1, 2, 4):
                    size = tuple(max(1, int(n * scale) // divisor) for n in pixels.size)
                    with pixels.resize(size, Image.Resampling.LANCZOS) as candidate:
                        for fmt, quality in formats:
                            model = _encode(candidate, fmt, quality=quality)
                            if len(model.data) <= MAX_IMAGE_BYTES:
                                return PreparedImage(original, model)
    except (OSError, ValueError) as exc:
        raise IrisImageError("图片解码或处理失败") from exc
    raise IrisImageError("有限缩放和编码后图片仍超过模型版字节上限", max_bytes=MAX_IMAGE_BYTES)

def _encode(image: Image.Image, image_format: str, *, quality: int | None = None) -> ImageData:
    output = BytesIO()
    options = {"quality": quality} if quality is not None else {}
    image.save(output, format=image_format, optimize=True, **options)
    return ImageData(output.getvalue(), _MIME_TYPES[image_format], *image.size)

def save_image(source: Path | bytes, *, cache_dir: Path, reuse_source: bool = False) -> SavedImage:
    """保存一次导入快照，两个文件完整关闭后才交付引用。"""
    try:
        data = source.read_bytes() if isinstance(source, Path) else source
        prepared = prepare_image(data)
        directory = cache_dir.resolve()
    except OSError as exc:
        raise IrisImageError("读取图片失败") from exc
    asset_id = uuid4().hex
    raw = prepared.original
    pending: list[tuple[Path, bytes]] = []
    if reuse_source and isinstance(source, Path):
        original = SavedImageFile(source.resolve(), raw.mime_type, raw.width, raw.height)
    else:
        original = _file_info(directory, asset_id, "original", raw)
        pending.append((original.path, raw.data))
    model = original
    if prepared.model is not raw:
        model = _file_info(directory, asset_id, "model", prepared.model)
        pending.append((model.path, prepared.model.data))
    created: list[Path] = []
    try:
        if pending:
            directory.mkdir(parents=True, exist_ok=True)
        for path, content in pending:
            with path.open("xb") as output:
                created.append(path)
                output.write(content)
    except OSError as exc:
        try:
            for path in created:
                path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            raise IrisImageError("图片保存失败且本次半成品无法清理") from cleanup_error
        raise IrisImageError("保存图片副本失败") from exc
    return SavedImage(original, model)

def _file_info(directory: Path, asset_id: str, role: str, image: ImageData) -> SavedImageFile:
    return SavedImageFile(directory / f"{asset_id}.{role}{_EXTENSIONS[image.mime_type]}",
                          image.mime_type, image.width, image.height)
__all__ = [
    "ImageData", "PreparedImage", "SavedImageFile", "SavedImage", "prepare_image", "save_image",
]
