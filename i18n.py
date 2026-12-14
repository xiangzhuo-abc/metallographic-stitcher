"""
Lightweight runtime Bilingual i18n module (zh / en) with hot-switching support.
- Zero external .qm compilation required; all strings live in one clean Python table.
- Automatically toggles Qt's built-in qt_zh_CN translator when available.
- Internal enum values and preset keys remain stable for 100% project/settings compatibility.
"""
_LANG = "zh"
_QT_TRANSLATOR = None
_QT_BTN_TRANSLATOR = None

SUPPORTED_LANGS = ("zh", "en")

BUILTIN_PRESET_EN = {
    "自定义": "Custom",
    "5X 物镜": "5X Objective",
    "10X 物镜": "10X Objective",
    "20X 物镜": "20X Objective",
    "50X 物镜": "50X Objective",
}
_BUILTIN_PRESET_REV = {v.lower(): k for k, v in BUILTIN_PRESET_EN.items()}
_BUILTIN_PRESET_REV.update({k.lower(): k for k in BUILTIN_PRESET_EN})

_ZH_QT_BTN_MAP = {
    "ok": "确定",
    "cancel": "取消",
    "yes": "是",
    "no": "否",
    "yes to all": "全部是",
    "no to all": "全部否",
    "close": "关闭",
    "apply": "应用",
    "reset": "重置",
    "save": "保存",
    "discard": "放弃",
    "open": "打开",
    "help": "帮助",
    "retry": "重试",
    "ignore": "忽略",
    "abort": "中止",
}

STRINGS = {
    # ---- Brand & Window ----
    "app.title": ("金相显微拼图工作台", "Metallographic Stitcher"),
    "app.ready": ("就绪", "Ready"),
    "app.stitching": ("拼接中", "Stitching"),
    "app.exporting": ("导出中", "Exporting"),
    "app.ai_busy": ("AI 修补中", "AI Inpainting"),
    "app.ai_busy_n": ("AI 修补中 ({n})", "AI Inpainting ({n})"),
    "app.stopping": ("正在停止", "Stopping"),
    "app.stopping_dots": ("正在停止...", "Stopping..."),
    "app.no_specimen": ("未选择试样", "No Specimen"),
    "app.lang_btn": ("EN", "中"),
    "app.lang_tooltip": ("切换至 English 界面", "Switch to 简体中文"),
    "app.mascot_tip": ("点击互动", "Click to wiggle"),
    "dlg.ok": ("确定", "OK"),
    "dlg.cancel": ("取消", "Cancel"),

    # ---- Sidebar ----
    "sb.drop_hint": ("拖入目录或图片", "Drop Folders or Images"),
    "sb.add_folder": ("添加目录", "Add Folder"),
    "sb.add_folder_tip": ("选择包含多张显微视野的试样文件夹进行拼接", "Select specimen folder(s) with microscope tiles"),
    "sb.add_images": ("导入单图", "Open Images"),
    "sb.add_images_tip": ("直接导入已拼好或单视野图片进行比例尺、标注、橡皮擦与导出", "Open single or stitched image(s) for inspection & annotation"),
    "sb.queue_title": ("试样队列", "Specimens"),
    "sb.queue_groups": ("{n} 组", "{n} items"),
    "sb.clear": ("清空", "Clear"),
    "sb.output_settings": ("输出设置", "Output"),
    "sb.out_placeholder": ("默认 stitched 目录", "Default: stitched/"),
    "sb.browse": ("选择", "Browse"),
    "sb.preview_img": ("生成预览图", "Save Preview"),
    "sb.crop_black": ("裁切黑边", "Auto-Crop"),
    "sb.flat_field": ("平场去暗角", "Flat-Field"),
    "sb.flat_field_tip": ("自动校正显微镜视野四周渐晕暗角，消除拼缝棋盘格明暗条纹", "Correct optical vignetting to remove checkerboard seam shading"),
    "sb.start_stitch": ("开始拼接", "Start Stitching"),
    "sb.stop": ("停止", "Stop"),

    # ---- Specimen Row ----
    "row.single": ("单图", "Single"),
    "row.pending": ("待拼接", "Pending"),
    "row.tiles_n": ("{n} 张", "{n} tiles"),
    "row.done": ("已完成", "Done"),
    "row.reblended": ("已重融", "Reblended"),
    "row.cancelled": ("已取消", "Cancelled"),
    "row.stopped": ("已停止", "Stopped"),
    "row.failed": ("失败", "Failed"),
    "row.loading_tiles": ("{n} 张 · 读取原图", "{n} tiles · Loading"),
    "row.menu_restitch": ("重新拼接此试样", "Re-stitch Specimen"),
    "row.menu_stitch_one": ("仅拼接此试样", "Stitch This Only"),
    "row.menu_reset": ("重置为原图", "Reset to Original"),
    "row.menu_remove": ("从队列移除", "Remove"),

    # ---- Top Toolbar ----
    "tb.zoom_out_tip": ("缩小", "Zoom Out"),
    "tb.zoom_100_tip": ("1:1 像素比例", "1:1 Pixel Scale"),
    "tb.zoom_in_tip": ("放大", "Zoom In"),
    "tb.fit": ("适应", "Fit"),
    "tb.fit_tip": ("适应窗口", "Fit to Window"),
    "tb.pan": ("平移", "Pan"),
    "tb.pan_tip": ("拖拽平移画布（滚轮可随时缩放，可直接拖动比例尺）", "Pan canvas (scroll to zoom, drag scale bar directly)"),
    "tb.measure": ("测距", "Measure"),
    "tb.measure_tip": ("在画布上拉线测量距离、角度、圆直径或多边形面积", "Measure line, angle, circle diameter or polygon area"),
    "tb.annotate": ("标注", "Annotate"),
    "tb.annotate_tip": ("添加自由文字、数字/字母标号与箭头指示", "Add text, number/letter badges and arrows"),
    "tb.eraser": ("橡皮擦", "Eraser"),
    "tb.eraser_tip": ("非破坏性智能修补或纯色覆盖擦除（支持 Ctrl+Z 撤销，[ / ] 调画笔）", "Non-destructive AI/texture inpaint or color fill (Ctrl+Z undo, [ / ] size)"),
    "tb.level": ("校直", "Level"),
    "tb.level_tip": ("沿界面拉一条线，自动将整张试样旋平", "Draw a reference line to level the specimen"),
    "tb.crop": ("框选", "Crop"),
    "tb.crop_tip": ("拉框选定核心区以导出高清裁剪图", "Select region of interest for full-res cropped export"),
    "tb.grid": ("拼缝", "Seams"),
    "tb.grid_tip": ("叠加显示每张原图视野边界与编号（点击选中，方向键微调，右键重融）", "Show tile seam overlay (click to select, arrows to nudge, right-click to reblend)"),
    "tb.grid_no_meta_tip": ("旧成图无瓦片元数据，重新拼接后可查看拼缝网格", "No tile metadata on legacy image; re-stitch to view seams"),
    "tb.undo_tip": ("撤销 (Ctrl+Z)", "Undo (Ctrl+Z)"),
    "tb.redo_tip": ("重做 (Ctrl+Y)", "Redo (Ctrl+Y)"),
    "tb.inspector": ("检视面板", "Inspector"),
    "tb.inspector_tip": ("展开/收起右侧检视与测量面板", "Toggle right inspection & analysis panel"),
    "tb.open_img": ("原图", "Image"),
    "tb.open_img_tip": ("用系统看图器打开全分辨率原图", "Open full-resolution image externally"),
    "tb.open_dir": ("目录", "Folder"),
    "tb.open_dir_tip": ("打开输出文件夹", "Open output folder"),
    "tb.help_tip": ("快捷键速查 (F1)", "Keyboard Shortcuts (F1)"),
    "tb.update_tip": ("检查更新 · v{ver}", "Check Updates · v{ver}"),
    "tb.update_avail_tip": ("发现新版本 {tag} · 点击更新", "Update available {tag} · Click to update"),
    "tb.theme_tip": ("当前主题：{name}（点击切换）", "Theme: {name} (Click to switch)"),

    # ---- Bottom Telemetry ----
    "ft.res": ("分辨率", "Resolution"),
    "ft.edges": ("重叠边", "Edges"),
    "ft.edges_val": ("{n} 条", "{n}"),
    "ft.mean_err": ("平均误差", "Mean Err"),
    "ft.max_err": ("最大误差", "Max Err"),
    "ft.elapsed": ("耗时", "Time"),

    # ---- Canvas Overlays & Context Menu ----
    "cv.loading": ("加载中...", "Loading..."),
    "cv.empty": ("拖入目录或图片开始", "Drop folders or images to start"),
    "cv.fit_zoom": ("适应窗口 · {pct}%", "Fit · {pct}%"),
    "cv.zoom_pct": ("缩放 · {pct}%{hd}", "Zoom · {pct}%{hd}"),
    "cv.compare_banner": ("原图对比中", "Comparing Original"),
    "cv.split_orig": ("原图", "Original"),
    "cv.split_curr": ("当前", "Current"),
    "cv.level_v": ("拉直 {delta:+.2f}°", "Vertical {delta:+.2f}°"),
    "cv.level_h": ("拉平 {delta:+.2f}°", "Level {delta:+.2f}°"),
    "cv.ctx_rename_m": ("重命名「{lbl}」", "Rename \"{lbl}\""),
    "cv.ctx_hide_mname": ("隐藏名称", "Hide Label"),
    "cv.ctx_show_mname": ("显示名称", "Show Label"),
    "cv.ctx_hide_m": ("隐藏「{lbl}」", "Hide \"{lbl}\""),
    "cv.ctx_del_m": ("删除「{lbl}」", "Delete \"{lbl}\""),
    "cv.ctx_edit_a": ("编辑「{txt}」", "Edit \"{txt}\""),
    "cv.ctx_hide_a": ("隐藏「{txt}」", "Hide \"{txt}\""),
    "cv.ctx_del_a": ("删除「{txt}」", "Delete \"{txt}\""),
    "cv.ctx_reset_sb": ("比例尺归位", "Reset Scale Bar Position"),
    "cv.ctx_open_tile": ("打开原图 · {name}", "Open Tile · {name}"),
    "cv.ctx_reblend": ("按微调位置快速重融", "Fast Reblend Nudged Tiles"),
    "cv.ctx_reset_tiles": ("还原瓦片偏移", "Reset Tile Nudges"),
    "cv.ctx_clear_tile": ("取消选中瓦片", "Deselect Tile"),
    "cv.dlg_add_text_title": ("添加文字标注", "Add Text Annotation"),
    "cv.dlg_text_prompt": ("标注文字：", "Text:"),
    "cv.dlg_arrow_title": ("箭头备注", "Arrow Label"),
    "cv.dlg_arrow_prompt": ("备注文字：", "Label:"),
    "cv.dlg_rename_title": ("重命名", "Rename"),
    "cv.dlg_rename_prompt": ("名称：", "Name:"),
    "cv.dlg_edit_annot_title": ("编辑标注", "Edit Annotation"),

    # ---- Inspector Panel ----
    "ins.sec_cal": ("标定与比例尺", "Calibration & Scale Bar"),
    "ins.obj": ("物镜", "Objective"),
    "ins.save": ("保存", "Save"),
    "ins.save_preset_tip": ("将当前 μm/px 另存为常用物镜预设", "Save current μm/px as an objective preset"),
    "ins.cal_line": ("拉线标定", "Calibrate"),
    "ins.cal_line_tip": ("按测距直线的已知物理长度自动计算 μm/px", "Compute μm/px from a reference line"),
    "ins.scale_bar": ("比例尺", "Scale Bar"),
    "ins.reset_pos": ("归位", "Reset"),
    "ins.reset_pos_tip": ("将自由拖动后的比例尺复位到预设角落", "Snap scale bar back to preset corner"),
    "ins.length": ("长度", "Length"),
    "ins.auto": ("自动", "Auto"),
    "ins.pos_br": ("右下", "Bottom-Right"),
    "ins.pos_bl": ("左下", "Bottom-Left"),
    "ins.pos_tr": ("右上", "Top-Right"),
    "ins.pos_tl": ("左上", "Top-Left"),
    "ins.pos_tip": ("预设停靠角落，也可在画布直接拖动比例尺", "Corner anchor (or drag scale bar on canvas)"),
    "ins.style_card": ("底板", "Card"),
    "ins.style_nobg": ("描边", "Outline"),
    "ins.color": ("颜色", "Color"),
    "ins.custom_color_tip": ("自定义颜色", "Custom Color"),
    "ins.pick_color": ("选择颜色", "Select Color"),

    "ins.sec_meas": ("测距", "Measurements"),
    "ins.copy": ("复制", "Copy"),
    "ins.copy_tip": ("复制测量数据表到剪贴板，可直接粘贴至 Excel", "Copy measurement table to clipboard (Excel-ready)"),
    "ins.csv_tip": ("导出测量明细与统计汇总为 CSV 表格", "Export measurements & stats as CSV"),
    "ins.kind": ("形态", "Shape"),
    "ins.kind_line": ("直线", "Line"),
    "ins.kind_angle": ("角度", "Angle"),
    "ins.kind_circle": ("圆直径", "Circle"),
    "ins.kind_polygon": ("多边形面积", "Polygon"),
    "ins.kind_tip": ("直线：拖拽或两点；角度：点三点；圆：圆心拖半径；多边形：逐点点击、双击或右键闭合", "Line: drag/2-click; Angle: 3 clicks; Circle: center-to-edge; Polygon: click vertices, double/right-click to close"),
    "ins.show": ("显示", "Show"),
    "ins.name": ("名称", "Label"),
    "ins.name_tip": ("关闭后仅显示测量数值", "Hide label prefix to show values only"),
    "ins.style": ("样式", "Style"),
    "ins.mstyle_ticks": ("工字端", "Ticks"),
    "ins.mstyle_arrows": ("双箭头", "Arrows"),
    "ins.mstyle_dots": ("圆点端", "Dots"),
    "ins.mstyle_dashed": ("虚线", "Dashed"),
    "ins.line_width": ("线宽", "Width"),
    "ins.meas_empty": ("暂无测距", "No measurements"),

    "ins.sec_annot": ("标注", "Annotations"),
    "ins.type": ("类型", "Type"),
    "ins.akind_text": ("文字", "Text"),
    "ins.akind_number": ("数字", "Number"),
    "ins.akind_letter": ("字母", "Letter"),
    "ins.akind_arrow": ("箭头", "Arrow"),
    "ins.arrow": ("箭头", "Arrow"),
    "ins.astyle_solid": ("实心", "Solid"),
    "ins.astyle_open": ("开放 V 形", "Open V"),
    "ins.astyle_dashed": ("虚线", "Dashed"),
    "ins.astyle_dot": ("圆点", "Dot"),
    "ins.thickness": ("粗细", "Stroke"),
    "ins.font_weight": ("字重", "Weight"),
    "ins.fw_light": ("细体", "Light"),
    "ins.fw_normal": ("常规", "Regular"),
    "ins.fw_bold": ("粗体", "Bold"),
    "ins.scale_uniform": ("等比", "Scale"),
    "ins.scale_x": ("横宽", "Width"),
    "ins.scale_y": ("纵高", "Height"),
    "ins.bg_badge": ("底框/徽章", "Badge"),
    "ins.annot_empty": ("暂无标注", "No annotations"),
    "ins.annot_empty_txt": ("(无文字)", "(No text)"),
    "ins.item_row_tip": ("单击选中，双击重命名", "Click to select, double-click to rename"),
    "ins.item_hide_tip": ("隐藏", "Hide"),
    "ins.item_show_tip": ("显示", "Show"),
    "ins.item_edit_tip": ("重命名 / 编辑", "Rename / Edit"),
    "ins.item_vis_tip": ("显示/隐藏", "Show / Hide"),
    "ins.item_del_tip": ("删除", "Delete"),
    "ins.slider_reset_tip": ("双击还原", "Double-click to reset"),

    # ---- Color Swatch Names ----
    "col.black": ("纯黑", "Black"),
    "col.white": ("纯白", "White"),
    "col.yellow": ("亮黄", "Yellow"),
    "col.red": ("警示红", "Red"),
    "col.green": ("青绿", "Green"),
    "col.blue": ("钴蓝", "Blue"),
    "col.amber": ("琥珀橙", "Amber"),
    "col.lgray": ("浅灰", "Light Gray"),
    "col.mgray": ("中灰", "Mid Gray"),

    "ins.sec_eraser": ("橡皮擦", "Eraser"),
    "ins.undo": ("撤销", "Undo"),
    "ins.mode": ("模式", "Mode"),
    "ins.er_inpaint": ("智能修补", "Smart Inpaint"),
    "ins.er_lama": ("AI 修补", "AI Inpaint"),
    "ins.er_color": ("纯色覆盖", "Color Fill"),
    "ins.brush": ("画笔", "Brush"),
    "ins.eyedropper": ("吸管", "Pick"),
    "ins.eyedropper_tip": ("在画布上点击吸取背景色作为覆盖颜色", "Sample background color from canvas"),
    "ins.strokes_n": ("{n} 笔", "{n}"),

    "ins.sec_rot_crop": ("旋转与框选", "Rotate & Crop"),
    "ins.zero": ("归零", "Reset"),
    "ins.crop_free": ("自由", "Free"),
    "ins.auto_crop": ("去黑边", "Auto-Crop"),
    "ins.auto_crop_tip": ("自动框选去除四周黑边的最大有效金相区域", "Fit largest valid rectangle inside black margins"),
    "ins.clear_crop": ("清除", "Clear"),

    "ins.sec_tone": ("画面微调", "Adjustments"),
    "ins.split": ("分屏", "Split"),
    "ins.split_tip": ("开启左右拖拽分屏，实时对比原图与当前效果", "Toggle split-screen before/after comparison"),
    "ins.compare": ("对比", "Hold"),
    "ins.compare_tip": ("按住查看未调色原图，松开恢复当前微调", "Hold to view unadjusted original"),
    "ins.reset": ("还原", "Reset"),
    "ins.hist_tip": ("亮度分布直方图", "Luminance Histogram"),
    "ins.wb": ("白平衡", "Auto WB"),
    "ins.wb_tip": ("自动校正显微镜光源偏色", "Auto-correct microscope illumination tint"),
    "ins.bright": ("亮度", "Brightness"),
    "ins.contrast": ("对比度", "Contrast"),
    "ins.sharp": ("锐度", "Sharpness"),
    "ins.clahe": ("晶界增强", "CLAHE"),
    "ins.clahe_tip": ("LAB 空间局部对比度增强，凸显晶界与析出相（双击还原）", "Local LAB contrast to enhance grain boundaries (double-click to reset)"),

    "ins.sec_phase": ("相占比", "Phase Fraction"),
    "ins.phase_tip": ("按灰度阈值统计气孔或第二相面积占比，框选裁剪时自动仅统计框内区域", "Compute pore/phase area fraction (scoped to crop box if active)"),
    "ins.phase_dark": ("暗相", "Dark Phase"),
    "ins.phase_bright": ("亮相", "Bright Phase"),
    "ins.phase_mode_tip": ("暗相：气孔/石墨/黑相；亮相：高反光析出相", "Dark: pores/graphite; Bright: reflective precipitates"),
    "ins.otsu_tip": ("使用 Otsu 算法自动计算最佳分割阈值", "Compute optimal threshold via Otsu's method"),
    "ins.thresh": ("阈值", "Threshold"),
    "ins.count_n": ("{n} 个", "{n} objs"),
    "ins.count_diam": ("{n} 个 · Ø {d}", "{n} · Ø {d}"),

    "ins.batch": ("批量", "Batch"),
    "ins.batch_tip": ("批量套用比例尺/增强参数并一键导出全部试样", "Batch apply settings and export all specimens"),
    "ins.export_hd": ("导出高清图", "Export Full-Res"),
    "ins.export_hd_tip": ("将校直、裁剪、比例尺、测距、标注与修补导出至全分辨率新文件", "Export full-resolution image with all edits"),
    "ins.exporting": ("正在导出...", "Exporting..."),

    # ---- Calibration Dialog ----
    "cal.title": ("按测距线标定", "Calibrate by Line"),
    "cal.remove_ref": ("标定后移除参考线", "Remove reference line after calibration"),
    "cal.invalid_title": ("无效标定值", "Invalid Value"),
    "cal.invalid_msg": ("请先输入或标定一个大于 0 的 μm/px 数值。", "Enter a μm/px value greater than 0 first."),
    "cal.save_title": ("保存物镜预设", "Save Objective Preset"),
    "cal.save_prompt": ("预设名称：", "Preset name:"),
    "cal.save_default": ("新物镜预设", "New Objective"),
    "cal.save_err_title": ("保存预设失败", "Failed to Save Preset"),
    "cal.save_err_msg": ("无法写入物镜预设文件：\n{err}", "Could not write preset file:\n{err}"),
    "cal.need_line_title": ("请先拉线", "Draw a Line First"),
    "cal.need_line_msg": ("请先使用「直线」测距工具画一条已知长度的线段。", "Draw a straight reference line with the Line measurement tool first."),

    # ---- Batch Export & Shortcuts Dialogs ----
    "batch.title": ("批量处理与导出", "Batch Process & Export"),
    "batch.header": ("批量处理", "Batch Process"),
    "batch.ready_n": ("{n} 组就绪", "{n} ready"),
    "batch.apply_scale": ("套用当前比例尺与标定", "Apply current scale bar & calibration"),
    "batch.apply_tone": ("套用当前画面增强", "Apply current tone adjustments"),
    "batch.auto_crop": ("自动裁切外圈黑边", "Auto-crop outer black margins"),
    "batch.dir_placeholder": ("默认沿用各试样原目录", "Default: each specimen's folder"),
    "batch.dir_btn": ("目录", "Folder"),
    "batch.dir_pick": ("选择批量导出目录", "Select Batch Output Folder"),
    "batch.format": ("格式", "Format"),
    "batch.apply_only": ("仅批量套用", "Apply Only"),
    "batch.apply_only_tip": ("将勾选的比例尺/画面增强应用到队列中全部试样并保存", "Save checked settings to all ready specimens"),
    "batch.close": ("关闭", "Close"),
    "batch.start": ("开始批量导出", "Export All"),
    "batch.none_title": ("无就绪试样", "No Ready Specimens"),
    "batch.none_msg": ("当前没有可导出的试样。", "There are no specimens ready to export."),
    "batch.prep": ("准备导出 0 / {total}", "Preparing 0 / {total}"),
    "batch.exporting_item": ("导出中 ({cur}/{total}) · {name}", "Exporting ({cur}/{total}) · {name}"),
    "batch.done_cnt": ("已完成 {done} / {total}", "Completed {done} / {total}"),
    "batch.stopped_cnt": ("已停止，已完成 {ok} / {total}", "Stopped ({ok} / {total} completed)"),
    "batch.done_title": ("批量导出完成", "Batch Export Complete"),
    "batch.done_msg": ("批量导出完成：成功 {ok} / {total} 组。", "Exported {ok} / {total} specimens."),
    "batch.failed_hdr": ("\n\n失败项：\n", "\n\nFailed:\n"),
    "batch.open_dir_q": ("\n\n是否打开输出目录？", "\n\nOpen output folder?"),

    "sc.title": ("快捷键", "Keyboard Shortcuts"),
    "sc.header": ("快捷键速查", "Shortcuts"),
    "sc.wheel": ("滚轮", "Scroll Wheel"),
    "sc.wheel_d": ("缩放画布", "Zoom around cursor"),
    "sc.pan": ("Space + 拖拽 / 中键", "Space + Drag / Middle"),
    "sc.pan_d": ("临时抓手平移", "Temporary hand pan"),
    "sc.fit": ("F / 双击空白", "F / Double-Click"),
    "sc.fit_d": ("适应窗口", "Fit to window"),
    "sc.undo_d": ("撤销", "Undo"),
    "sc.redo_d": ("重做", "Redo"),
    "sc.shift_d": ("45° 吸附 / 锁定正方形", "45° snap / Square lock"),
    "sc.poly": ("双击 / 右键 / Enter", "Dbl-Click / Right / Enter"),
    "sc.poly_d": ("闭合多边形测量", "Close polygon measurement"),
    "sc.brush_d": ("调整橡皮擦画笔半径", "Adjust eraser brush size"),
    "sc.nudge": ("方向键 / Shift+方向键", "Arrows / Shift+Arrows"),
    "sc.nudge_d": ("微调拼缝瓦片 1px / 5px", "Nudge selected seam tile 1px / 5px"),
    "sc.esc_d": ("取消绘制 / 返回抓手", "Cancel draw / Return to pan"),
    "sc.f1_d": ("快捷键速查", "Show shortcuts"),

    # ---- App Messages & Status ----
    "msg.copied_meas": ("已复制测量数据表", "Measurements copied to clipboard"),
    "msg.export_csv_title": ("导出测量数据表", "Export Measurements CSV"),
    "msg.csv_filter": ("CSV 表格 (*.csv)", "CSV Files (*.csv)"),
    "msg.exported_file": ("已导出：{name}", "Exported: {name}"),
    "msg.export_failed": ("导出失败", "Export Failed"),
    "msg.img_load_fail_status": ("读取图像失败：{name}", "Failed to load: {name}"),
    "msg.img_load_fail_title": ("图像读取失败", "Image Load Failed"),
    "msg.img_load_fail_body": ("无法解码图像文件：\n{path}", "Could not decode image:\n{path}"),
    "msg.batch_applied": ("已批量套用至 {n} 组试样", "Applied settings to {n} specimens"),
    "msg.reblending": ("正在按微调位置快速重融", "Fast reblending nudged tiles"),
    "msg.reblend_done": ("{name} 重融完成 ({s:.1f} s)", "{name} reblended ({s:.1f} s)"),
    "msg.reblend_cancelled": ("已取消重融", "Reblend cancelled"),
    "msg.reblend_fail_status": ("重融失败：{err}", "Reblend failed: {err}"),
    "msg.reblend_fail_title": ("重融失败", "Reblend Failed"),
    "msg.busy_exit_title": ("后台任务正在运行", "Task Running"),
    "msg.busy_exit_body": ("当前有拼接或高清导出任务正在后台运行。\n确定要安全停止并退出吗？", "A stitching or export task is still running.\nStop safely and exit?"),
    "msg.busy_wait_title": ("正在收尾写盘", "Finalizing Disk Write"),
    "msg.busy_wait_body": ("后台写盘尚未完全结束，请稍候片刻再关闭窗口。", "Background write is still finishing. Please wait a moment."),
    "msg.tile_nudged": ("已微调瓦片位置", "Tile position nudged"),
    "msg.open_fail_title": ("无法打开", "Cannot Open"),
    "msg.open_fail_body": ("无法用系统默认程序打开：\n{path}\n\n{err}", "Failed to open with default viewer:\n{path}\n\n{err}"),
    "msg.upd_checking": ("正在检查更新", "Checking for updates..."),
    "msg.upd_avail_status": ("发现新版本 {tag}", "Update available: {tag}"),
    "msg.upd_latest_title": ("已是最新版", "Up to Date"),
    "msg.upd_latest_body": ("当前 v{ver} 已是最新版本。", "v{ver} is already the latest version."),
    "msg.upd_fail_title": ("检查更新失败", "Update Check Failed"),
    "msg.upd_fail_body": ("无法连接 GitHub 获取最新版本：\n{err}", "Could not reach GitHub:\n{err}"),
    "msg.drop_dup_title": ("已在队列中", "Already in Queue"),
    "msg.drop_dup_body": ("拖入的图片或试样文件夹已经存在于当前队列中。", "Dropped image(s) or folder(s) are already in the queue."),
    "msg.drop_empty_title": ("未发现可用图片", "No Images Found"),
    "msg.drop_empty_body": ("拖入的路径中未找到图片文件或试样目录。", "No supported images or specimen folders found."),
    "msg.pick_folder_title": ("选择试样文件夹", "Select Specimen Folder"),
    "msg.folder_dup_body": ("所选试样文件夹已经存在于当前队列中。", "Selected folder is already in the queue."),
    "msg.folder_empty_body": ("所选目录中未找到图片文件或试样文件夹。", "No images or specimen folders found in selected directory."),
    "msg.pick_images_title": ("导入图片", "Open Images"),
    "msg.img_filter": ("图像文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;所有文件 (*.*)", "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;All Files (*.*)"),
    "msg.img_dup_body": ("所选图片已经存在于当前队列中。", "Selected image(s) are already in the queue."),
    "msg.img_unsup_title": ("格式不支持", "Unsupported Format"),
    "msg.img_unsup_body": ("所选文件不是受支持的图像格式。", "Selected file is not a supported image format."),
    "msg.reset_done": ("已重置为原图：{name}", "Reset to original: {name}"),
    "msg.pick_out_dir": ("选择拼接结果输出目录", "Select Output Folder"),
    "msg.queue_empty_title": ("队列为空", "Queue Empty"),
    "msg.queue_empty_body": ("请先拖入或添加试样文件夹，或导入单张图片。", "Add specimen folders or images first."),
    "msg.single_no_stitch_title": ("单图无需拼接", "No Stitching Needed"),
    "msg.single_no_stitch_body": ("当前队列均为单张图片，无需执行拼接。", "All items in the queue are single images."),
    "msg.all_done_title": ("队列均已完成", "All Done"),
    "msg.all_done_body": ("队列中全部多图试样均已拼接完成，是否全部重新拼接？", "All multi-tile specimens are already stitched. Re-stitch all?"),
    "msg.all_finished": ("已完成 {ok} / {total} 组", "Completed {ok} / {total}"),
    "msg.restore_title": ("发现历史编辑", "Previous Edits Found"),
    "msg.restore_body": ("「{name}」存在上次保存的编辑记录：\n{summary}", "\"{name}\" has saved edits:\n{summary}"),
    "msg.restore_yes": ("恢复上次编辑", "Restore Edits"),
    "msg.restore_no": ("打开原图", "Open Original"),
    "msg.src_missing_title": ("原图不存在", "Source Missing"),
    "msg.src_missing_body": ("找不到全分辨率原图：{path}", "Full-resolution source image not found: {path}"),
    "msg.export_save_title": ("导出高清编辑图", "Export Full-Res Image"),
    "msg.export_baking": ("正在烘焙导出高清编辑图", "Exporting full-resolution image..."),
    "exp.stage_read": ("读取全分辨率原图...", "Reading full-res source..."),
    "exp.stage_inpaint": ("AI 修补处理中 ({cur}/{tot})...", "AI inpainting ({cur}/{tot})..."),
    "exp.stage_adjust": ("应用调色与标注...", "Applying tone & overlays..."),
    "exp.stage_save": ("编码保存高清图...", "Encoding & saving image..."),
    "msg.export_done_status": ("已导出：{name} ({w:,}×{h:,})", "Exported: {name} ({w:,}×{h:,})"),
    "msg.export_done_title": ("导出完成", "Export Complete"),
    "msg.export_done_body": ("高清编辑图已保存：\n{path}\n尺寸：{w:,} × {h:,} px\n\n是否立即打开查看？", "Saved:\n{path}\nSize: {w:,} × {h:,} px\n\nOpen now?"),
    "msg.ai_ready": ("AI 修补模型已就绪", "AI inpainting model ready"),

    # ---- Project Summary & Analysis Table ----
    "proj.strokes": ("{n} 笔修补", "{n} strokes"),
    "proj.meas": ("{n} 项测量", "{n} measurements"),
    "proj.annots": ("{n} 处标注", "{n} annotations"),
    "proj.rot": ("旋转 {rot:+.1f}°", "Rotate {rot:+.1f}°"),
    "proj.crop": ("裁剪", "Crop"),
    "proj.tone": ("画面增强", "Adjustments"),
    "proj.sb": ("比例尺", "Scale Bar"),
    "proj.default": ("上次编辑记录", "Saved edits"),

    "tbl.specimen": ("试样", "Specimen"),
    "tbl.name": ("名称", "Label"),
    "tbl.type": ("类型", "Type"),
    "tbl.display": ("显示值", "Display"),
    "tbl.len_diam": ("长度/直径 ({u})", "Length/Diam ({u})"),
    "tbl.area": ("面积 ({u})", "Area ({u})"),
    "tbl.angle": ("角度 (°)", "Angle (°)"),
    "tbl.kind_line": ("直线", "Line"),
    "tbl.kind_angle": ("角度", "Angle"),
    "tbl.kind_circle": ("圆", "Circle"),
    "tbl.kind_polygon": ("多边形", "Polygon"),
    "tbl.stats": ("统计({t})", "Stats ({t})"),
    "tbl.mean_std": ("均值 {mean:.2f} ± {std:.2f} {u}", "Mean {mean:.2f} ± {std:.2f} {u}"),
    "tbl.min": ("最小 {v:.2f}", "Min {v:.2f}"),
    "tbl.max": ("最大 {v:.2f}", "Max {v:.2f}"),
    "tbl.stat_line": ("直线", "Line"),
    "tbl.stat_circle": ("圆直径", "Circle Diam"),
    "tbl.stat_area": ("面积", "Area"),
    "tbl.stat_angle": ("角度", "Angle"),

    # ---- Updater & AI Model Downloader ----
    "upd.title": ("发现新版本", "Update Available"),
    "upd.ignore": ("忽略", "Ignore"),
    "upd.web": ("网页下载", "Download Page"),
    "upd.later": ("稍后", "Later"),
    "upd.now": ("立即更新", "Update Now"),
    "upd.busy_title": ("后台任务运行中", "Task Running"),
    "upd.busy_body": ("请等待当前拼接或导出完成后再更新。", "Wait for stitching or export to finish before updating."),
    "upd.cancel": ("取消", "Cancel"),
    "upd.connecting": ("连接中", "Connecting"),
    "upd.dl_pct": ("下载中 {pct}%  ({done:.1f} / {total:.1f} MB)", "Downloading {pct}% ({done:.1f} / {total:.1f} MB)"),
    "upd.dl_mb": ("下载中 {done:.1f} MB", "Downloading {done:.1f} MB"),
    "upd.installing": ("正在安装更新", "Installing update..."),
    "upd.fail_title": ("更新失败", "Update Failed"),

    "ai.dl_title": ("下载 AI 修补模型", "Download AI Inpaint Model"),
    "ai.dl_header": ("LaMa 离线修补模型", "LaMa Offline Inpaint Model"),
    "ai.dl_start": ("开始下载", "Download"),
    "ai.dl_fail_title": ("下载失败", "Download Failed"),

    # ---- Theme Names ----
    "theme.cow": ("暖奶牛工坊", "Warm Cow Studio"),
    "theme.light": ("实验室浅色", "Lab Light"),
    "theme.dark": ("工业暗房", "Industrial Dark"),

    # ---- Stitching / Reblend Progress & Core Errors ----
    "st.load_feat": ("并行读取 {n} 张原图并提取特征...", "Reading {n} tiles & extracting features..."),
    "st.feat_prog": ("并行特征提取 ({done}/{n})", "Feature extraction ({done}/{n})"),
    "st.match_overlap": ("并行匹配重叠区域...", "Matching overlapping tiles..."),
    "st.stage_near": ("近邻亚像素配准", "Neighbor sub-pixel match"),
    "st.stage_spatial": ("空间闭环配准", "Spatial loop-closure match"),
    "st.stage_global": ("全局补全配准", "Global fallback match"),
    "st.stage_all": ("并行亚像素配准", "Sub-pixel registration"),
    "st.stage_retry": ("高灵敏度配准", "High-sensitivity match"),
    "st.low_tex_retry": ("检测到低纹理区域，启动高灵敏度二次匹配...", "Low-texture region detected, running second pass..."),
    "st.fft_fallback": ("启动 FFT 相位相关低纹理兜底配准...", "Running FFT phase-correlation fallback..."),
    "st.bundle_opt": ("全局平差优化坐标...", "Global bundle adjustment..."),
    "st.flat_field": ("拟合平场光照模型...", "Estimating flat-field illumination..."),
    "st.blend_start": ("亮度均衡与流式无缝融合 ({w}×{h})...", "Gain balancing & streaming blend ({w}×{h})..."),
    "st.blend_prog": ("流式融合 ({done}/{tot})", "Streaming blend ({done}/{tot})"),
    "st.auto_crop": ("自动裁切外圈黑边...", "Auto-cropping black borders..."),
    "st.saving": ("保存输出文件...", "Saving output files..."),
    "st.done": ("完成，误差 {err:.2f} px，耗时 {s:.1f} s", "Done, err {err:.2f} px, {s:.1f} s"),
    "st.reblend_thumbs": ("采样缩略图并计算增益...", "Sampling thumbnails & gains..."),
    "st.reblend_start": ("按微调坐标快速重融 ({w}×{h})...", "Fast reblending ({w}×{h})..."),
    "st.reblend_prog": ("快速重融 ({done}/{tot})", "Fast reblending ({done}/{tot})"),
    "st.reblend_save": ("保存重融成图...", "Saving reblended image..."),
    "st.reblend_done": ("重融完成，耗时 {s:.1f} s", "Reblend done ({s:.1f} s)"),

    "err.src_missing": ("找不到原图: {path}", "Source image not found: {path}"),
    "err.jpeg_limit": ("图像尺寸 ({w}×{h}) 超过 JPEG 65500 px 上限，请改用 PNG 或 TIFF 格式保存。", "Size ({w}×{h}) exceeds JPEG 65500 px limit; use PNG or TIFF."),
    "err.save_fail": ("编码保存图片失败: {path}", "Failed to encode/save image: {path}"),
    "err.few_imgs": ("文件夹中有效图片少于 2 张: {path}", "Fewer than 2 valid images in folder: {path}"),
    "err.read_corrupt": ("无法读取或图片已损坏: {name}", "Unreadable or corrupt image: {name}"),
    "err.size_mismatch": ("图片尺寸不一致: {name} 为 {iw}×{ih}，与首张图 {ew}×{eh} 不同。", "Image size mismatch: {name} is {iw}×{ih}, expected {ew}×{eh}."),
    "err.disconnected": ("部分图片无法自动连通（连通分组数: {n}），请检查图片是否有重叠区域。", "Tiles are disconnected ({n} groups); check tile overlap."),
    "err.tile_missing": ("找不到原始瓦片文件: {name}", "Original tile not found: {name}"),
    "err.reblend_few": ("有效瓦片不足 2 张，无法重融。", "Fewer than 2 valid tiles for reblend."),
    "err.tile_read": ("无法读取瓦片: {name}", "Failed to read tile: {name}"),
    "err.reblend_mismatch": ("瓦片分辨率不一致，无法直接快速重融，请重新拼接此试样。", "Tile sizes differ; please re-stitch this specimen."),
    "err.blend_read": ("融合阶段读取原图失败: {path}", "Failed to read tile during blending: {path}"),
    "err.cancelled": ("用户已取消", "Cancelled by user"),
    "err.ai_no_model": ("AI 修补模型尚未下载", "AI inpainting model not downloaded"),
    "err.ai_dl_fail": ("模型下载失败", "Model download failed"),
    "err.ai_sha_fail": ("模型 SHA-256 校验失败", "Model SHA-256 verification failed"),
    "err.dl_incomplete": ("下载不完整 ({done}/{total} 字节)", "Download incomplete ({done}/{total} bytes)"),
    "err.bad_url": ("不支持的下载地址协议", "Unsupported URL scheme"),
    "err.bad_redirect": ("重定向目标协议不受支持", "Unsupported redirect scheme"),
    "err.upd_sha_fail": ("安装包 SHA-256 校验失败", "Installer SHA-256 verification failed"),
    "err.upd_no_exe": ("更新压缩包中未找到主程序：{name}", "Executable not found in update archive: {name}"),
    "err.upd_bad_mode": ("不支持的更新模式或安装包格式：{mode}", "Unsupported update mode/package: {mode}"),
}


def current_lang():
    return _LANG


def is_en():
    return _LANG == "en"


def set_lang(lang, app=None):
    """Switch active language ('zh' | 'en') and sync Qt standard dialog translator if QApplication provided."""
    global _LANG
    nl = "en" if str(lang or "").lower().startswith("en") else "zh"
    _LANG = nl
    if app is not None:
        sync_qt_translator(app)
    return _LANG


def sync_qt_translator(app):
    """Install qt_zh_CN + standard button translator in Chinese mode; remove both in English mode."""
    global _QT_TRANSLATOR, _QT_BTN_TRANSLATOR
    if app is None:
        return
    from PyQt5.QtCore import QTranslator, QLibraryInfo
    for attr_name in ("_QT_TRANSLATOR", "_QT_BTN_TRANSLATOR"):
        old = globals().get(attr_name)
        if old is not None:
            try:
                app.removeTranslator(old)
            except Exception:
                pass
            try:
                old.setParent(None)
                old.deleteLater()
            except Exception:
                pass
            globals()[attr_name] = None
    if _LANG == "zh":
        tr_obj = QTranslator(app)
        tr_dir = QLibraryInfo.location(QLibraryInfo.TranslationsPath)
        if tr_dir and tr_obj.load("qt_zh_CN", tr_dir):
            app.installTranslator(tr_obj)
            _QT_TRANSLATOR = tr_obj

        class _ZhQtButtonTranslator(QTranslator):
            def isEmpty(self):
                return False

            def translate(self, context, sourceText, disambiguation=None, n=-1):
                if context in ("QPlatformTheme", "QDialogButtonBox") and sourceText:
                    key = sourceText.replace("&", "").strip().lower()
                    if key in _ZH_QT_BTN_MAP:
                        return _ZH_QT_BTN_MAP[key]
                return None

        btn_tr = _ZhQtButtonTranslator(app)
        app.installTranslator(btn_tr)
        _QT_BTN_TRANSLATOR = btn_tr


def tr(key, **kwargs):
    entry = STRINGS.get(key)
    if entry is None:
        text = key
    else:
        text = entry[1] if _LANG == "en" else entry[0]
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def translate_preset_name(key):
    """Translate built-in objective preset keys while keeping user-defined custom names verbatim."""
    k = str(key or "")
    if _LANG == "en":
        return BUILTIN_PRESET_EN.get(k, k)
    return k


def canonical_preset_key(name):
    """Map built-in EN/ZH preset display labels back to canonical internal preset keys."""
    s = str(name or "").strip()
    return _BUILTIN_PRESET_REV.get(s.lower(), s)
