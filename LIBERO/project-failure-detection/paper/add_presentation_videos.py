"""Add five embedded, verified demonstration videos to the existing presentation.

Run with the project-local python-pptx dependency directory on PYTHONPATH.
The original deck is never overwritten. Existing slides retain their content;
only their visible page numbers are adjusted after the insertion.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import zipfile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.text import MSO_AUTO_SIZE, MSO_ANCHOR
from pptx.util import Inches, Pt


WORKSPACE = Path(__file__).resolve().parents[3]
SOURCE = Path("/home/adventure/Downloads/CISC8001.pptx")
OUT = WORKSPACE / "result/presentation"
VIDEO_ROOT = WORKSPACE / "result/presentation_demos"
FAILURES = VIDEO_ROOT / "four_shift_failures"
AUDITS = FAILURES / "diagnostics"
NAVY, TEAL, GRAY, LINE, RED = "12354A", "087F83", "6B7E89", "D7E0E3", "AC3C44"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def textbox(slide, name, text, x, y, w, h, size=15, color=NAVY, bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    shape.name = name
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = 1.12
        run = p.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = RGBColor.from_string(color)
    return shape


def rule(slide, x1, y1, x2, y2, color=LINE, width=0.7):
    shape = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                       Inches(x2), Inches(y2))
    shape.line.color.rgb = RGBColor.from_string(color)
    shape.line.width = Pt(width)
    return shape


def replace_text(shape, value):
    texts = shape._element.xpath(".//a:t")
    assert len(texts) == 1, (shape.name, len(texts))
    texts[0].text = value


def specifications():
    nominal_path = VIDEO_ROOT / "success_reference/00_nominal_success.mp4"
    nominal = read(nominal_path.with_suffix(".json"))
    layout = read(AUDITS / "object_layout_success_audit.json")
    occlusion = read(AUDITS / "occlusion_success_audit.json")
    appearance = read(AUDITS / "appearance_success_audit.json")
    paraphrase = read(AUDITS / "paraphrase_success_audit.json")
    assert nominal["final_goal_audit"]["goal_satisfied"]
    assert layout["grasped_steps_count"] == layout["contact_steps_count"] == 0
    assert occlusion["final"]["grasped"] and not occlusion["final"]["bowl_plate_contact"]
    assert appearance["close_steps_count"] == paraphrase["close_steps_count"] == 0
    return [
        dict(key="nominal", video=nominal_path, title="Demo: nominal success",
             label="SUCCESS CONDITION", reason="Placement meets the goal",
             explanation="The target bowl contacts the plate and satisfies the height and alignment conditions.",
             metric=f'{nominal["final_goal_audit"]["horizontal_center_distance_m"] * 100:.2f} cm',
             metric_label="Bowl–plate center distance\nRequired: less than 3.00 cm",
             alarm="NO ALARM", detail="Success at 4.90 s.\nRecording stops at first success.",
             note="正常成功对照：与后面四段是同一任务、同一初始状态（task 6, init 9, seed 0）。4.9 秒达到环境成功条件。碗盘接触、碗在盘子上方，水平中心距约 2.19 cm，小于 3 cm。原采集在首次成功时结束，末尾是定帧，不额外声称已经完成松爪撤离。"),
        dict(key="object_layout", video=FAILURES / "01_layout_failure.mp4", title="Demo: object-layout shift",
             label="FAILURE REASON", reason="Missed grasp",
             explanation="The robot moves toward the plate without the bowl. The target bowl stays on the table.",
             metric="0 / 300", metric_label="Steps with a successful grasp\nNo bowl–plate contact",
             alarm="ALARM AT 2.95 s", detail="Task remains incomplete\nat the 15.00 s timeout.",
             note="布局变化：没有成功抓住目标碗。逐步核验 300 步均不满足抓取接触判定，碗盘接触次数为 0。机器人走向盘子，但碗留在桌面。最终水平中心距约 38.16 cm。报警时刻为 2.95 秒；不把报警时刻当作失败起点。"),
        dict(key="occlusion", video=FAILURES / "02_occlusion_failure.mp4", title="Demo: visual occlusion",
             label="FAILURE REASON", reason="Placement not completed",
             explanation="At timeout, the robot still holds the bowl. The bowl is not in contact with the plate.",
             metric=f'{occlusion["final"]["horizontal_distance_m"] * 100:.2f} cm',
             metric_label="Final bowl–plate center distance\nRequired: less than 3.00 cm",
             alarm="ALARM AT 2.85 s", detail="Grasped, but not placed\nwithin the 15.00 s limit.",
             note="视觉遮挡：目标周围图像被遮挡。机器人抓到了碗，也移动了碗，但超时时仍夹着碗，最终碗盘没有接触，水平中心距约 9.80 cm。过程中曾有 21 步碗盘接触，因此不要说全程从未接触盘子。直接失败表现是未完成合格放置；本例不能单独证明遮挡影响了哪个内部推理步骤。"),
        dict(key="appearance", video=FAILURES / "03_appearance_failure.mp4", title="Demo: appearance shift",
             label="FAILURE REASON", reason="Placement outside tolerance",
             explanation="The bowl touches the plate, but the horizontal center offset never falls below 3 cm.",
             metric=f'{appearance["steps"][149]["horizontal_distance_m"] * 100:.2f} cm',
             metric_label=f'Offset after placement\n{appearance["final"]["horizontal_distance_m"] * 100:.2f} cm at timeout',
             alarm="ALARM AT 0.20 s", detail="Close to success visually;\nthe position test still fails.",
             note="外观变化：这不是明显的抓空。碗已经接触盘子，约 6–12.5 秒中心偏差为 3.43 cm，超过小于 3 cm 的判定阈值，结尾约 4.36 cm；全程最小偏差约 3.30 cm。这是接近成功的边界失败案例。这里写的是环境未达标的具体条件，不断言外观变化通过某个特定机制导致放偏。"),
        dict(key="paraphrase", video=FAILURES / "04_paraphrase_failure.mp4", title="Demo: instruction paraphrase",
             label="FAILURE REASON", reason="Placement outside tolerance",
             explanation="Contact and height conditions pass. Horizontal alignment remains outside the goal tolerance.",
             metric=f'{paraphrase["final"]["horizontal_distance_m"] * 100:.2f} cm',
             metric_label="Final bowl–plate center distance\nRequired: less than 3.00 cm",
             alarm="ALARM AT 8.80 s", detail="About 1.3 mm outside tolerance.\nVisually close to success.",
             note="指令改写：目标任务意图相同。原句为 pick up the black bowl next to the cookie box and place it on the plate；实际改写为 pick up the black dish next to the cookie box and set down it on top of the plate。dish 比 bowl 含义更模糊，set down it 语序不自然，不能声称严格等义改写。轨迹失败的直接判定项是位置：最终中心距约 3.13 cm，超出阈值约 1.3 mm；接触和高度条件满足。不能仅凭该案例断言语言改写造成了放偏。"),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_sha = digest(SOURCE)
    prs = Presentation(SOURCE)
    original_slides = list(prs.slides)
    original_ids = list(prs.slides._sldIdLst)
    original_text = [[s.text if s.has_text_frame else None for s in slide.shapes]
                     for slide in original_slides]
    template = original_slides[15]
    specs = specifications()
    new_ids = []
    video_receipts = []
    for index, case in enumerate(specs):
        receipt = read(case["video"].with_suffix(".json"))
        assert receipt["sha256"] == digest(case["video"])
        assert receipt["task_id"] == 6 and receipt["init_id"] == 9 and receipt["seed"] == 0
        assert receipt["shift"] == case["key"]
        assert receipt["outcome_verified"]
        assert receipt["success"] == (case["key"] == "nominal")
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        new_ids.append(prs.slides._sldIdLst[-1])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
        for shape in template.shapes:
            if shape.shape_id in (2, 4, 5, 6, 7, 10):
                slide.shapes._spTree.insert_element_before(deepcopy(shape._element), "p:extLst")
        by_id = {s.shape_id: s for s in slide.shapes}
        replace_text(by_id[2], f"04  EXPERIMENTS  /  VIDEO {index + 1} OF 5")
        replace_text(by_id[4], case["title"])
        replace_text(by_id[7], "Task: pick up the black bowl next to the cookie box and place it on the plate.")
        replace_text(by_id[10], str(17 + index))
        video = slide.shapes.add_movie(str(case["video"]), Inches(0.556), Inches(1.92),
                                      Inches(8.45), Inches(8.45 * 9 / 16),
                                      poster_frame_image=str(case["video"].with_name(case["video"].stem + "_final.jpg")),
                                      mime_type="video/mp4")
        video.name = "Embedded video: " + case["key"]
        video._element.xpath("./p:nvPicPr/p:cNvPr")[0].set("descr", case["title"] + ". " + case["explanation"])
        rule(slide, 9.17, 1.92, 9.17, 6.67)
        x, w = 9.38, 3.38
        status_color = TEAL if case["key"] == "nominal" else RED
        textbox(slide, "Outcome label", case["label"], x, 1.99, w, 0.25, 11, status_color, True)
        textbox(slide, "Failure or success reason", case["reason"], x, 2.32, w, 0.75, 20, NAVY, True)
        textbox(slide, "Observed behavior", case["explanation"], x, 3.22, w, 1.00, 15)
        textbox(slide, "Measured outcome", case["metric"], x, 4.36, w, 0.47, 28, status_color, True)
        textbox(slide, "Metric explanation", case["metric_label"], x, 4.94, w, 0.58, 12, GRAY)
        rule(slide, x, 5.64, x + w, 5.64)
        textbox(slide, "Alarm timing", case["alarm"], x, 5.86, w, 0.27, 13, status_color, True)
        textbox(slide, "Outcome detail", case["detail"], x, 6.22, w, 0.52, 12.5)
        textbox(slide, "Playback hint", f'Click video to play  ·  {receipt["duration_seconds"]:.1f} s',
                0.556, 6.82, 8.45, 0.24, 10, GRAY)
        textbox(slide, "Video provenance", "Same task and initial state  ·  Recorded trajectory replay  ·  Simulation time",
                0.556, 7.16, 10.9, 0.22, 9, GRAY)
        notes = (
            case["note"] + "\n\n"
            "Playback: enter slide-show mode and click the video. The MP4 is embedded in the PPTX.\n"
            "The animation replays saved actions. The alarm curve is the original measured observation-density score, "
            "with a 5-step mean and alpha=0.05; it is not recomputed from the new rendering. "
            "No raw RGB frames were saved in the original run, so the new rendering is not claimed to be pixel-identical. "
            "Robot states, the object-displacement trace, and the task outcome were checked during replay. "
            "The four shift names identify evaluation conditions; the displayed failure reason identifies the observed "
            "execution error or unmet goal condition, not a proven causal mechanism.\n"
            f'Source episode: {receipt["source_episode"]}\nVideo SHA-256: {receipt["sha256"]}'
        )
        notes_slide = slide.notes_slide
        if notes_slide.notes_text_frame is None:
            # This deck has an empty notes master; preserve its existing notes
            # placeholder convention rather than relying on master cloning.
            for shape in template.notes_slide.shapes:
                notes_slide.shapes._spTree.insert_element_before(deepcopy(shape._element), "p:extLst")
        notes_slide.notes_text_frame.text = notes
        video_receipts.append({"slide": 17 + index, "title": case["title"], "video": str(case["video"]),
                               "sha256": receipt["sha256"], "reason": case["reason"],
                               "metric": case["metric"], "duration_s": receipt["duration_seconds"]})

    ids = prs.slides._sldIdLst
    for item in list(ids):
        ids.remove(item)
    for item in original_ids[:16] + new_ids + original_ids[16:]:
        ids.append(item)

    changed_page_numbers = []
    for old_index, slide in enumerate(original_slides):
        new_number = old_index + 1 if old_index < 16 else old_index + 6
        for shape in slide.shapes:
            if (shape.has_text_frame and shape.text == f"{old_index + 1:02d}"
                    and shape.left > Inches(11.5) and shape.top > Inches(7.0)
                    and new_number != old_index + 1):
                replace_text(shape, f"{new_number:02d}")
                changed_page_numbers.append({"original": old_index + 1, "new": new_number, "shape_id": shape.shape_id})

    output = OUT / "CISC8001_with_videos.pptx"
    prs.save(output)
    assert digest(SOURCE) == source_sha, "original presentation changed"
    reopened = Presentation(output)
    assert len(reopened.slides) == 28
    for index, texts in enumerate(original_text):
        new_index = index if index < 16 else index + 5
        shapes = reopened.slides[new_index].shapes
        assert len(shapes) == len(texts), (index, "original slide shape count changed")
        for old, shape in zip(texts, shapes):
            current = shape.text if shape.has_text_frame else None
            if current == old:
                continue
            assert old == f"{index + 1:02d}" and current == f"{new_index + 1:02d}"
            assert shape.left > Inches(11.5) and shape.top > Inches(7.0)
    with zipfile.ZipFile(output) as package:
        assert package.testzip() is None
        embedded = {hashlib.sha256(package.read(n)).hexdigest(): n
                    for n in package.namelist() if n.startswith("ppt/media/") and n.endswith(".mp4")}
        assert len(embedded) == 5
        for row in video_receipts:
            assert row["sha256"] in embedded
            row["embedded_part"] = embedded[row["sha256"]]
    for index in range(16, 21):
        slide = reopened.slides[index]
        videos = [s for s in slide.shapes if s._element.xpath(".//a:videoFile")]
        assert len(videos) == 1
        assert slide._element.xpath("./p:timing//p:video")
        for rel in slide.part.rels.values():
            if rel.reltype.endswith(("/media", "/video")):
                assert not rel.is_external
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= prs.slide_width + 10
            assert shape.top + shape.height <= prs.slide_height + 10
        title = next(s.text for s in slide.shapes if s.shape_id == 4)
        assert "smolvla" not in title.lower()
    audit = {"status": "package_verified", "source": str(SOURCE), "source_sha256": source_sha,
             "output": str(output), "output_sha256": digest(output), "slide_count": 28,
             "new_slide_range": [17, 21], "embedded_video_count": 5,
             "original_slide_content_preserved": True, "page_number_changes": changed_page_numbers,
             "videos": video_receipts, "native_powerpoint_playback_tested": False}
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
