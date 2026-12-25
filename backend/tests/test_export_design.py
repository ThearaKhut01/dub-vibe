"""The export half of the canvas editor.

The preview and FFmpeg consume the same normalised numbers, so these tests pin
the translation: what the graph looks like, where the caption lands, and — in
the last test — that the graph actually runs in FFmpeg at the platform size.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from backend.app import export_design, main
from backend.app.export_design import Design, caption_ass, frame_filter_graph, normalize_design


def design(*, platform: str = 'vertical', background: dict | None = None,
           video: dict | None = None, subtitle: dict | None = None,
           blur_box: dict | None = None) -> Design:
    payload = {
        'platform': platform,
        'background': {
            'mode': 'blur', 'blur': 20, 'color': '#112233', 'from': '#000000', 'to': '#ffffff',
            **(background or {}),
        },
        'video': {'x': 0, 'y': 0, 'size': 1, 'rotation': 0, 'flipH': False, 'flipV': False, **(video or {})},
        'subtitle': {'enabled': True, 'x': 0.5, 'y': 0.88, 'size': 0.06, **(subtitle or {})},
        'blur_box': {
            'enabled': False, 'x': 0.05, 'y': 0.78, 'w': 0.9, 'h': 0.14, 'strength': 20,
            **(blur_box or {}),
        },
    }
    parsed = normalize_design(payload)
    assert parsed is not None
    return parsed


def test_normalize_design_clamps_and_defaults():
    parsed = normalize_design({'platform': 'nope', 'video': {'size': 9, 'x': -4}, 'subtitle': {'y': 2}})
    assert parsed is not None
    assert parsed.platform == 'original'
    assert parsed.size == 1.0          # clamped from 9
    assert parsed.x == -1.0            # clamped from -4
    assert parsed.caption_y == 1.0     # clamped from 2
    assert normalize_design(None) is None
    assert normalize_design('nonsense') is None


def test_blur_frame_splits_scales_and_blurs_by_width():
    graph, label = frame_filter_graph(design(video={'size': 0.8}), 1080, 1920)
    assert label == '[v]'
    assert graph.startswith('[0:v]split=2[bg][fg]')
    # 20 at a 1080-wide frame is 30 px of luma radius (the slider is calibrated at 720).
    assert 'boxblur=luma_radius=30:luma_power=2' in graph
    assert 'scale=864:-2' in graph      # 0.8 * 1080
    assert 'overlay=x=(W-w)/2+0:y=(H-h)/2+0' in graph
    assert 'setsar=1[vframe]' in graph
    assert graph.endswith('[vframe]format=yuv420p[v]')


def test_offset_is_half_a_frame_per_unit():
    graph, _ = frame_filter_graph(design(video={'x': 0.5, 'y': -0.5}), 1080, 1920)
    assert 'x=(W-w)/2+270' in graph     # 0.5 * 1080 * 0.5
    assert 'y=(H-h)/2+-480' in graph    # -0.5 * 1920 * 0.5


def test_colour_and_gradient_backgrounds_replace_the_blurred_copy():
    colour, _ = frame_filter_graph(design(background={'mode': 'color', 'color': '#112233'}), 1080, 1920)
    assert 'color=c=0x112233:s=1080x1920[bgd]' in colour
    assert 'split=2' not in colour

    gradient, _ = frame_filter_graph(
        design(background={'mode': 'gradient', 'from': '#010203', 'to': '#aabbcc'}), 1080, 1920,
    )
    assert 'gradients=s=1080x1920:c0=0x010203:c1=0xaabbcc' in gradient


def test_flip_happens_before_rotation():
    graph, _ = frame_filter_graph(design(video={'flipH': True, 'rotation': 30, 'size': 1}), 1080, 1920)
    chain = graph.split('[fg]', 1)[1].split('[fgs]', 1)[0]
    assert chain.index('hflip') < chain.index('rotate=')


def test_blur_box_crops_blurs_and_lays_the_patch_back():
    graph, _ = frame_filter_graph(
        design(blur_box={'enabled': True, 'x': 0.1, 'y': 0.7, 'w': 0.8, 'h': 0.2, 'strength': 20}),
        1080, 1920,
    )
    # 0.1*1080, 0.7*1920, 0.8*1080, 0.2*1920 and a 30 px radius at this width.
    assert '[bpatch]crop=864:384:108:1344,boxblur=luma_radius=30:luma_power=2[bblur]' in graph
    assert '[bmain][bblur]overlay=108:1344[vbox]' in graph
    # The patch goes on after the frame is composed, before the caption.
    assert graph.index('[vbox]format=yuv420p') > graph.index('overlay=108:1344')


def test_blur_box_is_skipped_when_disabled_or_strength_is_zero():
    off = frame_filter_graph(design(blur_box={'enabled': False}), 1080, 1920)[0]
    assert 'bpatch' not in off
    zero = frame_filter_graph(design(blur_box={'enabled': True, 'strength': 0}), 1080, 1920)[0]
    assert 'bpatch' not in zero


def test_caption_is_burned_last_so_it_stays_on_the_final_frame():
    graph, _ = frame_filter_graph(design(), 1080, 1920, caption_file='C\\:/tmp/a.ass')
    assert graph.endswith("format=yuv420p,ass='C\\:/tmp/a.ass':shaping=complex[v]")


def test_caption_ass_uses_the_same_normalised_position():
    ass = caption_ass(
        [{'start': 1.0, 'end': 2.5, 'text': 'Hello {world}'}],
        1080, 1920, design(subtitle={'x': 0.5, 'y': 0.25, 'size': 0.1}),
    )
    assert 'PlayResX: 1080' in ass and 'PlayResY: 1920' in ass
    assert 'Style: Default,Arial,215,' in ass            # 0.1 * 1920 * 1.12 (libass metric scale)
    assert '{\\pos(540,480)}Hello \\{world\\}' in ass     # 0.5 * 1080, 0.25 * 1920
    assert 'Dialogue: 0,0:00:01.00,0:00:02.50,Default' in ass


def test_caption_splits_a_line_into_timed_cues():
    ass = caption_ass(
        [{'start': 0, 'end': 3, 'text': 'one two three four five six'}],
        1080, 1920, design(subtitle={'wordsPerLine': 3}),
    )
    dialogues = [line for line in ass.splitlines() if line.startswith('Dialogue:')]
    assert len(dialogues) == 2
    assert dialogues[0].startswith('Dialogue: 0,0:00:00.00,0:00:01.50,') and 'one two three' in dialogues[0]
    assert dialogues[1].startswith('Dialogue: 0,0:00:01.50,0:00:03.00,') and 'four five six' in dialogues[1]


def test_caption_stays_one_cue_when_the_split_is_off():
    ass = caption_ass(
        [{'start': 0, 'end': 3, 'text': 'one two three four'}],
        1080, 1920, design(),
    )
    dialogues = [line for line in ass.splitlines() if line.startswith('Dialogue:')]
    assert len(dialogues) == 1
    assert 'one two three four' in dialogues[0]
    assert '\\N' not in dialogues[0]


def test_khmer_captions_use_leelawadee_ui_and_wrap_without_breaking_coeng():
    khmer = 'គាត់ស្ថិតក្នុងវ័យកំពូលមានពុកចង្ការខ្មៅនិងមានទម្រង់មុខមុតស្រួចណាស់។'
    ass = caption_ass([{'start': 0.0, 'end': 4.0, 'text': khmer}], 1080, 1920, design())
    assert 'WrapStyle: 0' in ass
    assert 'Style: Default,Leelawadee UI,' in ass
    dialogues = [line for line in ass.splitlines() if line.startswith('Dialogue:')]
    assert len(dialogues) == 1
    body = dialogues[0].split('}', 1)[1]
    assert '\\N' in body, 'long Khmer line wraps so it cannot clip off a 9:16 vertical frame'
    # No line break may sever a Khmer coeng (U+17D2) from its subscript consonant.
    for part in body.split('\\N'):
        assert not part.endswith('\u17d2')
        assert not part.startswith('\u17d2')


def test_khmer_spaceless_text_splits_when_words_per_line_is_set():
    khmer = 'គាត់ស្ថិតក្នុងវ័យកំពូលមានពុកចង្ការខ្មៅនិងមានទម្រង់មុខមុតស្រួចណាស់។'
    ass = caption_ass([{'start': 0.0, 'end': 4.0, 'text': khmer}], 1080, 1920, design(subtitle={'wordsPerLine': 2}))
    dialogues = [line for line in ass.splitlines() if line.startswith('Dialogue:')]
    assert len(dialogues) >= 2


def test_parts_export_burns_chunk_relative_ass_captions(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda tool: tool)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.5)
    monkeypatch.setattr(main, '_is_readable_audio', lambda ffprobe, path: True)
    probe = subprocess.CompletedProcess(
        [], 0,
        stdout=json.dumps({
            'format': {'duration': '10.0'},
            'streams': [{'codec_type': 'audio'}, {'codec_type': 'video', 'width': 160, 'height': 90}],
        }),
        stderr='',
    )
    styled_captions: list[tuple[str, str]] = []

    def fake_style(ffmpeg, src, dest, w, h, fit, design=None, caption_file=None):
        assert caption_file is not None and caption_file.is_file()
        styled_captions.append((Path(src).name, caption_file.read_text(encoding='utf-8')))
        Path(dest).write_bytes(b'styled')

    async def fake_threadpool(fn, *args, **kwargs):
        if fn is subprocess.run:
            return probe
        return fn(*args, **kwargs)

    async def fake_run_tool(command: list[str]) -> None:
        Path(command[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[-1]).write_bytes(b'part')

    monkeypatch.setattr(main, 'run_in_threadpool', fake_threadpool)
    monkeypatch.setattr(main, '_run_tool', fake_run_tool)
    monkeypatch.setattr(main, '_apply_platform_style', fake_style)

    media = tmp_path / 'movie.mp4'
    c1, c2, clip1, clip2 = tmp_path / 'c1.mkv', tmp_path / 'c2.mkv', tmp_path / 'l1.mp3', tmp_path / 'l2.mp3'
    for f in (media, c1, c2, clip1, clip2):
        f.write_bytes(b'x')

    pid = 'parts-burn-test'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'duration_seconds': 10.0, 'target_language': 'Khmer',
        'chunks': [
            {'index': 1, 'path': str(c1), 'start': 0.0, 'duration': 5.0},
            {'index': 2, 'path': str(c2), 'start': 5.0, 'duration': 5.0},
        ],
        'segments': [
            {'id': 's1', 'start': 1.0, 'end': 2.0, 'speaker': 'Speaker 1', 'text': 'a', 'translation': 'សួស្តី។'},
            {'id': 's2', 'start': 6.0, 'end': 7.5, 'speaker': 'Speaker 1', 'text': 'b', 'translation': 'អរគុណ។'},
        ],
        'audio_segments': [
            {'id': 's1', 'start': 1.0, 'end': 2.0, 'source_start': 1.0, 'text': 'សួស្តី។', 'voice': 'edge:Male Voice A', 'path': str(clip1), 'trimmed': True},
            {'id': 's2', 'start': 6.0, 'end': 7.5, 'source_start': 6.0, 'text': 'អរគុណ។', 'voice': 'edge:Male Voice A', 'path': str(clip2), 'trimmed': True},
        ],
    }
    try:
        response = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid, 'include_subtitles': True, 'burn_subtitles': True,
            'export_mode': 'parts', 'deliver_to_folder': False,
            'design': {'platform': 'vertical', 'subtitle': {'enabled': True, 'x': 0.5, 'y': 0.88, 'size': 0.06}},
        })
        assert response.status_code == 200, response.text
        assert [name for name, _ in styled_captions] == ['part_001.mp4', 'part_002.mp4']
        # Both clips have mocked 0.5 s duration, so Part 1 is 1.0..1.5 and Part 2 (6.0..6.5 - 5.0) is 1.0..1.5.
        assert '0:00:01.00,0:00:01.50' in styled_captions[0][1] and 'សួស្តី។' in styled_captions[0][1]
        assert '0:00:01.00,0:00:01.50' in styled_captions[1][1] and 'អរគុណ។' in styled_captions[1][1]
        assert 'Style: Default,Leelawadee UI,' in styled_captions[0][1]
        assert not list((tmp_path / 'data' / pid / 'export' / 'parts').glob('*.ass'))
    finally:
        main.projects.pop(pid, None)


def test_request_model_accepts_a_design():
    from backend.app.models import ProcessingRequest

    payload = ProcessingRequest(project_id='p', design={'platform': 'vertical', 'video': {'size': 0.5}})
    assert payload.design is not None
    assert ProcessingRequest(project_id='p').design is None


FFMPEG = shutil.which('ffmpeg')


@pytest.mark.skipif(FFMPEG is None, reason='ffmpeg is not installed')
def test_frame_graph_runs_in_ffmpeg(tmp_path: Path):
    """The graph must actually parse and produce the platform frame."""
    source = tmp_path / 'src.mp4'
    subprocess.run(
        [FFMPEG, '-y', '-f', 'lavfi', '-i', 'testsrc=size=640x360:rate=15:duration=1',
         '-pix_fmt', 'yuv420p', str(source)],
        check=True, capture_output=True,
    )
    caption = tmp_path / 'c.ass'
    caption.write_text(
        caption_ass([{'start': 0, 'end': 1, 'text': 'ok'}], 1080, 1920,
                    design(subtitle={'x': 0.5, 'y': 0.8, 'size': 0.08})),
        encoding='utf-8',
    )
    out = tmp_path / 'out.mp4'
    main._apply_platform_style(
        FFMPEG, str(source), str(out), 1080, 1920, 'blur',
        design=design(
            video={'size': 0.7, 'rotation': 12, 'flipH': True, 'x': 0.1, 'y': -0.05},
            blur_box={'enabled': True, 'x': 0.1, 'y': 0.6, 'w': 0.8, 'h': 0.2, 'strength': 15},
        ),
        caption_file=caption,
    )
    assert out.is_file() and out.stat().st_size > 1000
    probe = subprocess.run(
        [shutil.which('ffprobe') or 'ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height', '-of', 'json', str(out)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(probe.stdout)['streams'][0]
    assert (stream['width'], stream['height']) == (1080, 1920)


@pytest.mark.parametrize('style_key', [
    'bold_pop', 'karaoke', 'typewriter', 'one_word', 'neon', 'pop_3d', 'gradient', 'beast',
])
def test_caption_styles_generate_valid_ass_for_latin_and_khmer(style_key: str):
    d = design(subtitle={'style': style_key, 'x': 0.5, 'y': 0.85, 'size': 0.07})
    assert d.caption_style == style_key

    ass_en = caption_ass([{'start': 0.0, 'end': 2.0, 'text': 'Hello viral world'}], 1080, 1920, d)
    dialogues = [line for line in ass_en.splitlines() if line.startswith('Dialogue:')]
    assert dialogues, f'no dialogues produced for {style_key}'

    if style_key == 'one_word':
        assert len(dialogues) == 3
    elif style_key == 'karaoke':
        assert '\\kf' in ass_en
    elif style_key == 'typewriter':
        assert '\\alpha&HFF&\\t(' in ass_en
    elif style_key == 'neon':
        assert 'Style: NeonGlow,' in ass_en and '\\blur10' in ass_en
    elif style_key == 'pop_3d':
        assert 'Style: Pop3DShadow,' in ass_en and 'Style: Pop3DMid,' in ass_en
    elif style_key == 'gradient':
        assert ass_en.count('\\1c&H00') >= 5
    elif style_key == 'beast':
        assert '&H0000E5FF' in ass_en and '\\frz' in ass_en
    elif style_key == 'bold_pop':
        assert '\\fscx112\\fscy112' in ass_en

    # Khmer coeng subscripts must never be torn apart by grapheme-level tags,
    # and ASS Spacing must be 0 so libass keeps HarfBuzz complex shaping enabled.
    khmer = 'ត្រលប់ទៅទី សួស្តីពិភពលោក'
    ass_km = caption_ass([{'start': 0.0, 'end': 2.0, 'text': khmer}], 1080, 1920, d)
    assert 'Leelawadee UI' in ass_km
    assert '\u17d2{' not in ass_km
    for style_line in [line for line in ass_km.splitlines() if line.startswith('Style:')]:
        fields = style_line.split(',')
        assert fields[13] == '0', f'Khmer style {style_key} has non-zero Spacing: {style_line}'


def test_unknown_caption_style_falls_back_to_default():
    parsed = normalize_design({'subtitle': {'style': 'nonexistent_style'}})
    assert parsed is not None
    assert parsed.caption_style == 'default'


@pytest.mark.skipif(FFMPEG is None, reason='ffmpeg is not installed')
def test_all_caption_styles_burn_cleanly_in_ffmpeg(tmp_path: Path):
    """Every new ASS style must parse and burn cleanly through real FFmpeg/libass."""
    source = tmp_path / 'src.mp4'
    subprocess.run(
        [FFMPEG, '-y', '-f', 'lavfi', '-i', 'testsrc=size=320x180:rate=12:duration=1',
         '-pix_fmt', 'yuv420p', str(source)],
        check=True, capture_output=True,
    )
    for style_key in ('bold_pop', 'karaoke', 'typewriter', 'one_word', 'neon', 'pop_3d', 'gradient', 'beast'):
        caption = tmp_path / f'{style_key}.ass'
        caption.write_text(
            caption_ass(
                [{'start': 0.0, 'end': 1.0, 'text': 'Hello viral world'}],
                360, 640,
                design(subtitle={'style': style_key, 'x': 0.5, 'y': 0.82, 'size': 0.07}),
            ),
            encoding='utf-8',
        )
        out = tmp_path / f'{style_key}.mp4'
        main._apply_platform_style(
            FFMPEG, str(source), str(out), 360, 640, 'color',
            design=design(background={'mode': 'color', 'color': '#111827'}, subtitle={'style': style_key}),
            caption_file=caption,
        )
        assert out.is_file() and out.stat().st_size > 1000, f'FFmpeg burn failed for {style_key}'
