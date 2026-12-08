"""Chapter-local pairing report adapter and common geometry."""

from fractions import Fraction
from math import ceil, floor

from comic_spread_matching import analyze_chapter
from PIL import Image


def analyze_chapters(chapters, target, direction, spreadshift=False):
    """Build an analyzing v3 report from (title, [(source_id, path), ...]).

    Caller excludes the independent cover and supplies CBZ chapter boundaries.
    """
    if direction not in ('rtl', 'ltr'):
        raise ValueError('Pairing direction must be rtl or ltr')
    ordered = [(title, list(pages)) for title, pages in chapters]
    if any(not pages for _, pages in ordered):
        raise ValueError('Pairing chapters must contain pages')
    if any(type(source_id) is not int or source_id < 1
           for _, pages in ordered for source_id, _ in pages):
        raise ValueError('Source IDs must be positive integers')
    for _, pages in ordered:
        pages.sort(key=lambda page: page[0])
    ordered.sort(key=lambda chapter: chapter[1][0][0])
    source_ids = [source_id for _, pages in ordered for source_id, _ in pages]
    if source_ids != sorted(set(source_ids)):
        raise ValueError('Chapter source ranges must be ordered and disjoint')
    report = dict(version=3, state='analyzing', target=list(target), direction=direction,
                  chapters=[], groups=[], pages=[])
    for chapter_id, (title, pages) in enumerate(ordered, 1):
        source_ids = [source_id for source_id, _ in pages]
        analysis = analyze_chapter([path for _, path in pages], direction=direction,
                                   modes=['auto'], exhaustive=False)
        pairing = analysis.get_pairing(mode='auto', spreadshift=bool(spreadshift))

        def anchor_report(anchor):
            if anchor is None:
                return None
            result = dict(source_ids=[source_ids[index] for index in anchor.pages], score=anchor.score)
            if anchor.method.value != 'rgb':
                result['method'] = anchor.method.value
            return result

        native = pairing.reason == 'wide_image'
        report['chapters'].append(dict(
            id=chapter_id, title=title, source_ids=source_ids,
            mode='native' if native else 'paired',
            spreadshift=bool(spreadshift) if native else pairing.effective_spreadshift,
            reason=pairing.reason, opening_anchor=anchor_report(pairing.opening_anchor),
            anchor=anchor_report(pairing.body_anchor)))
        for group in pairing.groups:
            report['groups'].append(dict(
                id=len(report['groups']) + 1, chapter_id=chapter_id,
                source_ids=[source_ids[index] for index in group.pages], mode=group.mode.value))
    return report


def pair_geometry(sizes, crop_boxes, target, upscale=True):
    """Return two v2 geometry dictionaries from accepted native crop candidates.

    Native crop mode, first-color exemption, margin and area limits must already
    be applied by the caller; this function preserves both horizontal candidates.
    """
    if len(sizes) != 2 or len(crop_boxes) != 2:
        raise ValueError('Common geometry requires two pages')
    width, height = target
    if width < 1 or height < 1:
        raise ValueError('Target dimensions must be positive')
    boxes = []
    for (w, h), box in zip(sizes, crop_boxes):
        l, t, r, b = [Fraction(str(value)) for value in box]
        if not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError('Crop candidate must lie within the source image')
        boxes.append((l, t, r, b))
    top = min(box[1] / size[1] for box, size in zip(boxes, sizes))
    bottom = max(box[3] / size[1] for box, size in zip(boxes, sizes))
    crops = [[floor(box[0]), floor(top * h), ceil(box[2]), ceil(bottom * h)]
             for box, (_, h) in zip(boxes, sizes)]
    ratios = [Fraction(r - l, b - t) for l, t, r, b in crops]
    content_height = floor(min(height, width / max(ratios)))
    if not upscale:
        content_height = min(content_height, *(b - t for _, t, _, b in crops))
    if content_height < 1:
        raise ValueError('Pair cannot fit the target at a positive common height')
    geometries = []
    for crop, ratio in zip(crops, ratios):
        rendered_width = max(1, floor(ratio * content_height))
        geometries.append(dict(crop_box=crop, rendered_size=[rendered_width, content_height]))
    return geometries


def resize_method(crop_box, rendered_size):
    """Use LANCZOS if either dimension shrinks, otherwise BICUBIC."""
    l, t, r, b = crop_box
    return (Image.Resampling.LANCZOS if rendered_size[0] < r - l or rendered_size[1] < b - t
            else Image.Resampling.BICUBIC)
