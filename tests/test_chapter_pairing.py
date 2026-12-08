from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comic_spread_matching import ChapterPairing
from PIL import Image

from kindlecomicconverter.chapter_pairing import analyze_chapters, pair_geometry, resize_method


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def pages(self, count, start=1, wide_at=None):
        result = []
        for index in range(count):
            path = self.root / f'{start + index}.png'
            Image.new('RGB', (100, 100) if index == wide_at else (50, 100), 'white').save(path)
            result.append((start + index, path))
        return result

    def test_no_candidate_uses_fallback_with_single_edges(self):
        for shift, expected in ((False, [[1, 2], [3]]), (True, [[1], [2, 3]])):
            report = analyze_chapters([('nested/chapter', self.pages(3))], [100, 200], 'ltr', shift)
            self.assertEqual(report['chapters'][0]['reason'], 'spreadshift')
            self.assertIsNone(report['chapters'][0]['anchor'])
            self.assertEqual([g['source_ids'] for g in report['groups']], expected)
            self.assertEqual(report['version'], 3)
            self.assertEqual(report['state'], 'analyzing')
            self.assertEqual(report['pages'], [])

    def test_real_pixels_detect_both_reading_directions(self):
        for direction in ('rtl', 'ltr'):
            pages = self.pages(3)
            first_x, second_x = (2, 47) if direction == 'rtl' else (47, 2)
            for (_, path), x in zip(pages[:2], (first_x, second_x)):
                with Image.open(path) as source:
                    image = source.copy()
                for y in range(100):
                    value = 60 if y // 2 % 2 else 180
                    image.putpixel((x, y), (value, value, value))
                image.save(path)
            report = analyze_chapters([('chapter', pages)], [100, 200], direction, True)
            self.assertEqual(report['chapters'][0]['opening_anchor'], dict(source_ids=[1, 2], score=0))
            self.assertFalse(report['chapters'][0]['spreadshift'])

    def test_real_inner_strips_detect_both_directions_when_edges_differ(self):
        for direction in ('rtl', 'ltr'):
            pages = self.pages(3)
            edge_columns = ((0, 7), (42, 49))
            first_side, second_side = edge_columns if direction == 'rtl' else edge_columns[::-1]
            for page, side, offset in ((pages[0], first_side, 0), (pages[1], second_side, 12)):
                _, path = page
                with Image.open(path) as source:
                    image = source.copy()
                for y in range(100):
                    value = (60 if y // 2 % 2 else 180) + offset
                    for x in range(side[0], side[1] + 1):
                        image.putpixel((x, y), (value, value, value))
                image.save(path)
            report = analyze_chapters([('chapter', pages)], [100, 200], direction, True)
            anchor = report['chapters'][0]['opening_anchor']
            self.assertEqual(anchor['source_ids'], [1, 2])
            self.assertEqual(anchor['method'], 'strip')
            self.assertEqual(set(anchor), {'source_ids', 'method', 'score'})
            self.assertGreaterEqual(anchor['score'], .93)
            self.assertFalse(report['chapters'][0]['spreadshift'])

    def test_real_outermost_profiles_detect_narrow_contours_in_both_directions(self):
        profile = [0] * 20 + [160] + [0] * 26 + [40, 160, 150]
        for direction in ('rtl', 'ltr'):
            pages = self.pages(4)
            columns = (0, 49) if direction == 'rtl' else (49, 0)
            for (_, path), x in zip(pages[1:3], columns):
                with Image.open(path) as source:
                    image = source.copy()
                for y in range(100):
                    image.putpixel((x, y), (profile[y // 2],) * 3)
                image.save(path)
            chapter = analyze_chapters([('chapter', pages)], [100, 200], direction)['chapters'][0]
            self.assertEqual(chapter['anchor'], dict(source_ids=[2, 3], score=1, method='edge_profile'))
            self.assertTrue(chapter['spreadshift'])

    def test_chapters_and_source_ids_sort_numerically_with_unique_global_groups(self):
        pages = self.pages(4, start=9)
        report = analyze_chapters([('second', pages[2:][::-1]), ('first', pages[:2][::-1])], [100, 200], 'rtl')
        self.assertEqual([c['source_ids'] for c in report['chapters']], [[9, 10], [11, 12]])
        self.assertEqual([c['id'] for c in report['chapters']], [1, 2])
        self.assertEqual([g['id'] for g in report['groups']], [1, 2])
        self.assertEqual([g['chapter_id'] for g in report['groups']], [1, 2])

    def test_duplicate_and_interleaved_source_ranges_rejected(self):
        pages = self.pages(4)
        for chapters in ([('a', pages[:2]), ('b', pages[1:])],
                         [('a', pages[::2]), ('b', pages[1::2])], [('a', [])]):
            with self.assertRaises(ValueError):
                analyze_chapters(chapters, [100, 200], 'rtl')


    def test_external_auto_results_map_indices_and_anchor_methods_to_v3(self):
        methods = ('rgb', 'strip', 'strip_fallback', 'edge_profile')
        pages = [(source_id, Path(f'page-{source_id}.png')) for source_id in (10, 12, 15, 20, 22, 30, 35)]
        for direction in ('rtl', 'ltr'):
            sides = ['right', 'left'] if direction == 'rtl' else ['left', 'right']
            for opening in methods:
                for body in methods:
                    with self.subTest(direction=direction, opening=opening, body=body):
                        pairing = ChapterPairing.from_dict(dict(
                            mode='auto', opening_anchor=dict(pages=[0, 1], method=opening, score=.97),
                            body_anchor=dict(pages=[3, 4], method=body, score=.98), unified_anchor=None,
                            reason='detected', fallback_spreadshift=False, effective_spreadshift=True,
                            groups=[dict(pages=indices, mode='paired' if len(indices) == 2 else 'single',
                                         sides=sides if len(indices) == 2 else ['center'])
                                    for indices in ([0, 1], [2], [3, 4], [5, 6])]))
                        with patch('kindlecomicconverter.chapter_pairing.analyze_chapter') as analyze:
                            analyze.return_value.get_pairing.return_value = pairing
                            report = analyze_chapters([('chapter', pages[::-1])], (100, 200), direction)
                        analyze.assert_called_once_with([path for _, path in pages], direction=direction,
                                                        modes=['auto'], exhaustive=False)
                        analyze.return_value.get_pairing.assert_called_once_with(mode='auto', spreadshift=False)
                        self.assertEqual(set(report), {'version', 'state', 'target', 'direction', 'chapters', 'groups', 'pages'})
                        self.assertEqual((report['version'], report['state'], report['target'], report['pages']),
                                         (3, 'analyzing', [100, 200], []))
                        chapter = report['chapters'][0]
                        self.assertEqual(chapter['source_ids'], [10, 12, 15, 20, 22, 30, 35])
                        self.assertEqual((chapter['id'], chapter['title'], chapter['mode'], chapter['reason'],
                                          chapter['spreadshift']), (1, 'chapter', 'paired', 'detected', True))
                        for field, method, ids, score in (
                                ('opening_anchor', opening, [10, 12], .97), ('anchor', body, [20, 22], .98)):
                            expected = dict(source_ids=ids, score=score)
                            if method != 'rgb':
                                expected['method'] = method
                            self.assertEqual(chapter[field], expected)
                        self.assertEqual(report['groups'], [
                            dict(id=index, chapter_id=1, source_ids=ids,
                                 mode='paired' if len(ids) == 2 else 'single')
                            for index, ids in enumerate(([10, 12], [15], [20, 22], [30, 35]), 1)])

    def test_last_wide_page_forces_whole_chapter_native_with_config_shift(self):
        for shift in (False, True):
            report = analyze_chapters([('wide', self.pages(5, wide_at=4))], [100, 200], 'rtl', shift)
            chapter = report['chapters'][0]
            self.assertEqual((chapter['reason'], chapter['mode'], chapter['spreadshift']),
                             ('wide_image', 'native', shift))
            self.assertIsNone(chapter['opening_anchor'])
            self.assertIsNone(chapter['anchor'])
            self.assertEqual([g['source_ids'] for g in report['groups']], [[1], [2], [3], [4], [5]])
            self.assertEqual([g['mode'] for g in report['groups']], ['native'] * 5)

    def test_single_page_never_crosses_chapter_boundary(self):
        pages = self.pages(2)
        report = analyze_chapters([('a', pages[:1]), ('b', pages[1:])], [100, 200], 'rtl')
        self.assertEqual([g['mode'] for g in report['groups']], ['single', 'single'])
        self.assertEqual([g['source_ids'] for g in report['groups']], [[1], [2]])

    def test_invalid_ids_and_direction_rejected_before_external_analysis(self):
        for ids in ((0,), (-1,), (True,), (1.0,), ('1',), (1, '2'), (None,), (1, 1)):
            with self.subTest(ids=ids), patch('kindlecomicconverter.chapter_pairing.analyze_chapter') as analyze:
                with self.assertRaises(ValueError):
                    analyze_chapters([('chapter', [(source_id, Path('page.png')) for source_id in ids])],
                                     [100, 200], 'rtl')
                analyze.assert_not_called()
        with patch('kindlecomicconverter.chapter_pairing.analyze_chapter') as analyze:
            with self.assertRaises(ValueError):
                analyze_chapters([], [100, 200], 'vertical')
            analyze.assert_not_called()

    def test_external_image_errors_propagate(self):
        with patch('kindlecomicconverter.chapter_pairing.analyze_chapter', side_effect=OSError('invalid image')):
            with self.assertRaisesRegex(OSError, 'invalid image'):
                analyze_chapters([('chapter', [(1, Path('page.png'))])], [100, 200], 'rtl')

    def test_empty_book_preserves_empty_report(self):
        report = analyze_chapters([], [100, 200], 'rtl')
        self.assertEqual(report, dict(version=3, state='analyzing', target=[100, 200], direction='rtl',
                                      chapters=[], groups=[], pages=[]))

class GeometryTests(unittest.TestCase):
    def test_normalized_vertical_union_and_preserved_inner_and_outer_sides(self):
        geometry = pair_geometry([(100, 300), (120, 500)],
                                 [(4.5, 31, 96.1, 270), (7.1, 49, 113.2, 451)],
                                 [150, 400])
        self.assertEqual([g['crop_box'] for g in geometry], [[4, 29, 97, 271], [7, 49, 114, 451]])
        self.assertEqual([g['rendered_size'][1] for g in geometry], [390, 390])
        self.assertEqual([g['rendered_size'][0] for g in geometry], [149, 103])
        self.assertTrue(all(set(g) == {'crop_box', 'rendered_size'} for g in geometry))

    def test_no_upscale_uses_smallest_cropped_height(self):
        for upscale, expected in ((False, 100), (True, 300)):
            geometry = pair_geometry([(50, 100), (100, 200)], [(0, 0, 50, 100), (0, 0, 100, 200)],
                                     [200, 300], upscale)
            self.assertEqual([g['rendered_size'] for g in geometry], [[expected // 2, expected]] * 2)

    def test_exact_fraction_boundaries_and_full_source_candidates(self):
        geometry = pair_geometry([(100, 300), (100, 300)], [(0, 29, 100, 271)] * 2, [100, 300])
        self.assertEqual(geometry[0]['crop_box'], [0, 29, 100, 271])
        self.assertEqual(geometry[0]['rendered_size'], [100, 242])
        full = pair_geometry([(100, 200)] * 2, [(0, 0, 100, 200)] * 2, [100, 200])
        self.assertEqual(full[0], dict(crop_box=[0, 0, 100, 200], rendered_size=[100, 200]))

    def test_minimum_width_and_resize_filter(self):
        geometry = pair_geometry([(1, 1000)] * 2, [(0, 0, 1, 1000)] * 2, [100, 100])
        self.assertEqual(geometry[0]['rendered_size'], [1, 100])
        self.assertEqual(resize_method([0, 0, 1, 1000], [1, 100]), Image.Resampling.LANCZOS)
        self.assertEqual(resize_method([0, 0, 100, 200], [100, 200]), Image.Resampling.BICUBIC)
        self.assertEqual(resize_method([0, 0, 100, 200], [200, 400]), Image.Resampling.BICUBIC)

    def test_bad_crop_and_unrenderable_target_rejected(self):
        for box in ((-1, 0, 10, 20), (0, 0, 11, 20), (0, 10, 10, 10)):
            with self.assertRaises(ValueError):
                pair_geometry([(10, 20)] * 2, [box] * 2, [10, 20])
        with self.assertRaises(ValueError):
            pair_geometry([(100, 1)] * 2, [(0, 0, 100, 1)] * 2, [1, 1])


if __name__ == '__main__':
    unittest.main()
