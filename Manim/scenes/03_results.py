"""TV4: data-driven Scene 3, eight segments / 190 seconds (without audio).

Demo:    $env:KAN_SCENE3_DEMO='1'; python -m manim -ql ... ResultsScene
Official: remove KAN_SCENE3_DEMO; provide results/summary.json and its source CSV.
See tv4_scene03_notes.md for commands, provenance checks and handoff details.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import textwrap

import numpy as np
from manim import (
    Axes, Circle, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
    MathTex, RIGHT, RoundedRectangle, Scene, Square, SVGMobject,
    Triangle, UP, VGroup, VMobject, config,
)

SCENES_DIR = Path(__file__).resolve().parent
if str(SCENES_DIR) not in sys.path:
    sys.path.insert(0, str(SCENES_DIR))
from style import (
    CARD_BG, DATA_CORAL, GRID_COLOR, KAN_TEAL, MLP_AMBER, PRIMARY_BLUE,
    TEXT_LIGHT, TEXT_MUTED, apply_shared_theme, make_citation_badge,
    make_label, make_section_header,
)
from results_data import REPO_ROOT, axis_mode, grid_series, load_results, select_comparison

apply_shared_theme()


def label(text, size=24, color=TEXT_LIGHT, width=None, bold=False):
    item = make_label(text, font_size=size, color=color, weight='BOLD' if bold else 'NORMAL')
    if width and item.width > width:
        item.scale_to_fit_width(width)
    return item


def formula(name, expression, width=7):
    if shutil.which('latex') and shutil.which('dvisvgm'):
        item = MathTex(expression, color=TEXT_LIGHT)
    else:
        path = REPO_ROOT / 'Manim/assets/tv4' / f'{name}.svg'
        if not path.exists():
            raise FileNotFoundError(f'Tạo công thức trước: python {path.parent / "generate_math_assets.py"}')
        item = SVGMobject(str(path), fill_color=TEXT_LIGHT, stroke_width=0)
    item.scale_to_fit_width(width)
    return item


def card(title, body, *, width=3.5, height=2.7, color=PRIMARY_BLUE):
    background = RoundedRectangle(width=width, height=height, corner_radius=.16,
                                  fill_color=CARD_BG, fill_opacity=1,
                                  stroke_color=GRID_COLOR, stroke_width=1.5)
    heading = label(title, 24, color, width=width-.4, bold=True)
    heading.move_to(background.get_top() + DOWN * .4)
    text = label(body, 22, width=width-.45)
    if text.height > height-.95:
        text.scale_to_fit_height(height-.95)
    text.move_to(background.get_center() + DOWN*.2)
    return VGroup(background, heading, text)


def number(value):
    return '0' if value == 0 else f'{value:.3g}'


class ResultsScene(Scene):
    """Fixed narrative; numerical statements are taken from validated inputs."""

    def construct(self):
        demo_enabled = os.getenv('KAN_SCENE3_DEMO') == '1'
        default = 'fixtures/tv4_scene03_demo_summary.json' if demo_enabled else 'results/exports/summary.json'
        path = Path(os.getenv('KAN_SCENE3_SUMMARY', default))
        if not path.is_absolute():
            path = REPO_ROOT / path
        csv_path = os.getenv('KAN_SCENE3_CSV')
        if csv_path and not Path(csv_path).is_absolute():
            csv_path = REPO_ROOT / csv_path
        self.data = load_results(path, csv_path=csv_path, allow_demo=demo_enabled)
        self.demo = self.data['_mode'] == 'demo'
        self.factor = .1 if os.getenv('KAN_SCENE3_QUICK') == '1' else 1.0
        self.steps = int(os.getenv('KAN_SCENE3_STEPS', '600'))
        self.max_iter = int(os.getenv('KAN_SCENE3_MAX_ITER', '20'))
        self.curve = grid_series(self.data)
        self.comparison = select_comparison(self.data, steps=self.steps, max_iter=self.max_iter)
        self.timings = []
        self.expected_time = 0.0
        self.layout_issues = []
        self.watermark = label('DEMO — CHƯA CÓ KẾT QUẢ THẬT' if self.demo
                               else 'KẾT QUẢ ĐÃ ĐỐI CHIẾU CSV', 16,
                               DATA_CORAL if self.demo else KAN_TEAL, width=7)
        self.watermark.to_edge(UP, buff=.15).to_edge(RIGHT, buff=.45)
        self.add(self.watermark)
        self._intro()
        self._setup()
        self._parameters()
        self._grid()
        self._time()
        self._paper()
        self._limits()
        self._conclusion()
        self._manifest(path)

    def play_scaled(self, *animations, duration=.8):
        self.play(*animations, run_time=duration*self.factor)

    def begin_part(self, name, title, subtitle, source):
        self.part_start = self.renderer.time
        self.part_name = name
        self.next_section(name)
        old = [obj for obj in self.mobjects if obj is not self.watermark]
        if old:
            self.play_scaled(*[FadeOut(obj) for obj in old], duration=.35)
        header = make_section_header(title, subtitle)
        # Reserve the top line for the persistent provenance watermark.
        header.shift(DOWN*.3)
        badge = make_citation_badge(source)
        if badge.width > 9:
            badge.scale_to_fit_width(9)
            badge.to_edge(DOWN, buff=.22).to_edge(RIGHT, buff=.35)
        self.add(header, badge)
        mode = label('SỐ MINH HỌA BỐ CỤC' if self.demo else 'Test chỉ dùng đánh giá',
                     15, DATA_CORAL if self.demo else TEXT_MUTED, width=4)
        mode.to_edge(DOWN, buff=.28).to_edge(LEFT, buff=.45)
        self.add(mode)

    def end_part(self, duration):
        half_w, half_h = config.frame_width/2, config.frame_height/2
        for item in self.mobjects:
            if (item.get_left()[0] < -half_w-.02 or item.get_right()[0] > half_w+.02
                    or item.get_top()[1] > half_h+.02 or item.get_bottom()[1] < -half_h-.02):
                self.layout_issues.append(self.part_name)
        self.expected_time += duration*self.factor
        target_frames = round(self.expected_time*config.frame_rate)
        remaining_frames = target_frames-round(self.renderer.time*config.frame_rate)
        if remaining_frames > 0:
            self.wait(remaining_frames/config.frame_rate)
        self.timings.append({'section': self.part_name, 'start_s': round(self.part_start, 3),
                             'end_s': round(self.renderer.time, 3)})

    def note(self, text, color=TEXT_MUTED):
        item = label(text, 19, color, width=12.7).move_to(DOWN*2.92)
        self.play_scaled(FadeIn(item), duration=.5)
        return item

    def _intro(self):
        self.begin_part('01_question', 'Từ kiến trúc đến thực nghiệm',
                        'So độ chính xác, dung lượng và chi phí', 'Nguồn: KAN v5, §3.1; đặc tả nhóm')
        a = card('KAN', 'Hàm học được\ntrên các cạnh', color=KAN_TEAL).shift(LEFT*3)
        b = card('MLP', 'Mô hình đối chứng\nnhiều mức tham số', color=MLP_AMBER).shift(RIGHT*3)
        self.play_scaled(FadeIn(a, shift=RIGHT*.3), FadeIn(b, shift=LEFT*.3), duration=1.1)
        self.note('Cùng điều kiện đánh giá: sai số và chi phí thay đổi thế nào?', TEXT_LIGHT)
        self.end_part(15)

    def _setup(self):
        self.begin_part('02_setup', 'Bài toán và cách đánh giá',
                        'Hàm tổng hợp hai biến trên miền [-1, 1] × [-1, 1]',
                        'Nguồn: dataset_exp_sin_y2.yaml; experiment_spec.md')
        target = formula('target', r'f(x_1,x_2)=\exp(\sin(\pi x_1)+x_2^2)', 7.5)
        target.move_to(UP*1.45)
        self.play_scaled(FadeIn(target), duration=.8)
        cards = VGroup(card('TRAIN · 1.000', 'Cập nhật\ntham số', height=2.1, color=PRIMARY_BLUE),
                       card('VAL · 200', 'Chọn cấu hình\nvà kiểm độ nhạy', height=2.1, color=MLP_AMBER),
                       card('TEST · 1.000', 'Đánh giá\ntrên mẫu mới', height=2.1, color=KAN_TEAL))
        cards.arrange(RIGHT, buff=.35).move_to(DOWN*.55)
        self.play_scaled(*[FadeIn(c, shift=UP*.15) for c in cards], duration=1.2)
        metric = formula('rmse', r'\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2}', 3.8)
        metric.move_to(DOWN*2.15)
        self.play_scaled(FadeIn(metric),duration=.8)
        self.note('RMSE càng thấp càng tốt · CPU, float64; không dùng test để chọn cấu hình.'
                  if not self.demo else 'RMSE càng thấp càng tốt · Đây là bản minh họa bố cục.')
        self.end_part(20)

    def chart(self, xs, ys, x_title, *, log_x=False, x_labels=None):
        y_mode = axis_mode(ys)
        if log_x:
            x_low, x_high = math.floor(math.log10(min(xs))), math.ceil(math.log10(max(xs)))
            if x_high == x_low: x_high += 1
            x_step = 1
            ticks_x = list(range(x_low, x_high+1))
            tx = lambda x: math.log10(x)
            x_text = lambda x: f'{10**x:g}'
        else:
            x_low, x_high = min(xs), max(xs)
            if x_low == x_high: x_high = x_low+1
            x_step = max((x_high-x_low)/4, .1)
            ticks_x = list(x_labels) if x_labels else np.linspace(x_low, x_high, 5)
            tx = lambda x: x
            x_text = lambda x: x_labels[x] if x_labels else f'{x:.2g}'
        if y_mode == 'log':
            y_low, y_high = math.floor(math.log10(min(ys))), math.ceil(math.log10(max(ys)))
            if y_high == y_low: y_high += 1
            ty = lambda y: math.log10(y)
            ticks_y = range(y_low, y_high+1)
            y_text = lambda y: f'{10**y:g}'
            y_step = 1
        else:
            y_low, y_high = 0, max(max(ys)*1.15, .01)
            ty = lambda y: y
            ticks_y = np.linspace(y_low, y_high, 5)
            y_text = lambda y: f'{y:.2g}'
            y_step = y_high/4
        axes = Axes(x_range=[x_low,x_high,x_step], y_range=[y_low,y_high,y_step],
                    x_length=8.0, y_length=3.55, tips=False,
                    axis_config={'color': GRID_COLOR, 'include_ticks': False, 'stroke_width': 2})
        axes.move_to(LEFT*1.45+DOWN*.25)
        items = [axes]
        for x in ticks_x:
            items.append(label(x_text(x), 16).next_to(axes.c2p(float(x),y_low), DOWN, buff=.12))
        for y in ticks_y:
            items.append(label(y_text(y), 16).next_to(axes.c2p(x_low,float(y)), LEFT, buff=.12))
        items.append(label(x_title + (' · log' if log_x else ''), 20, width=8)
                     .next_to(axes, DOWN, buff=.45))
        items.append(label('RMSE · ' + y_mode, 20, width=4)
                     .next_to(axes, UP, buff=.15).align_to(axes, LEFT))
        def position(x,y): return axes.c2p(tx(float(x)),ty(float(y)))
        return VGroup(*items), position

    def markers(self, points, position, *, x_field='params'):
        group = VGroup()
        for point in points:
            x, y = point[x_field], point['test_rmse_mean']
            color = KAN_TEAL if point['model']=='KAN' else MLP_AMBER
            if point['model']=='KAN':
                dot = Dot(radius=.085, color=color)
            elif point['activation']=='tanh':
                dot = Triangle(color=color, fill_opacity=1).scale(.075)
            else:
                dot = Square(side_length=.14, color=color, fill_opacity=1)
            dot.move_to(position(x,y))
            group.add(dot)
            sd = point['test_rmse_std']
            if sd is not None:
                lower, upper = max(0,y-sd), y+sd
                bar = Line(position(x,lower),position(x,upper), color=color, stroke_width=2)
                group.add(bar)
                for value in (lower,upper):
                    center = position(x,value)
                    group.add(Line(center+LEFT*.06,center+RIGHT*.06,color=color,stroke_width=2))
        return group

    def _parameters(self):
        self.begin_part('03_parameters', 'Độ chính xác theo số tham số',
                        'Mỗi khung so cùng ngân sách và cùng nhóm seed/split',
                        'Nguồn: demo bố cục' if self.demo else f'Nguồn: CSV đối chiếu · {self.data["code_commit"][:12]}')
        budgets = sorted({200,400,600,800,1000,self.steps})
        views = [(s,select_comparison(self.data,steps=s,max_iter=self.max_iter,seed=42)) for s in budgets]
        views = [(s,p) for s,p in views if p]
        if self.comparison:
            views.append((self.steps,self.comparison))
        if not views:
            self.add(card('Chưa đủ dữ liệu ghép cặp', 'Cần cùng checkpoint,\nmax_iter và seed/split.', width=8, height=2.5))
            self.end_part(45); return
        all_points = [p for _,points in views for p in points]
        y_bounds = [v for p in all_points for v in
                    (p['test_rmse_mean'],max(0,p['test_rmse_mean']-(p['test_rmse_std'] or 0)),
                     p['test_rmse_mean']+(p['test_rmse_std'] or 0))]
        axes, pos = self.chart([p['params'] for p in all_points], y_bounds,
                               'Số tham số học được', log_x=True)
        self.play_scaled(Create(axes), duration=1.2)
        previous = VGroup()
        for steps, points in views:
            kan = points[0]
            focal = next((p for p in points if p['config_id']=='mlp_d2_w11'
                          and p['params']==45 and kan['params']==45 and steps==self.steps),None)
            body = (f'KAN: G={kan["G"]}\n{kan["params"]} tham số\n\n'
                    f'{len(points)-1} cấu hình MLP\n{kan["n_seeds"]} seed/điểm')
            if focal:
                body = (f'Cùng 45 tham số\nKAN RMSE: {number(kan["test_rmse_mean"])}\n'
                        f'MLP RMSE: {number(focal["test_rmse_mean"])}\n\n'
                        f'{kan["n_seeds"]} seed/cấu hình')
            status = card(f'{steps} BƯỚC TỐI ƯU',
                          body,
                          width=3.25,height=3.25,color=KAN_TEAL).move_to(RIGHT*4.7)
            markers = self.markers(points,pos)
            if len(previous): self.play_scaled(FadeOut(previous),duration=.4)
            self.play_scaled(FadeIn(markers),FadeIn(status),duration=.9)
            if focal:
                rings = VGroup(Circle(radius=.16,color=KAN_TEAL).move_to(pos(kan['params'],kan['test_rmse_mean'])),
                               Circle(radius=.21,color=MLP_AMBER).move_to(pos(focal['params'],focal['test_rmse_mean'])))
                self.play_scaled(Create(rings),duration=.7)
                self.play_scaled(FadeOut(rings),duration=.5)
            previous = VGroup(markers,status)
            self.wait(2*self.factor)
        legend = label('● KAN\n■ MLP SiLU\n▲ MLP Tanh',17,width=3.1)
        legend.move_to(RIGHT*4.7+DOWN*2.22)
        self.play_scaled(FadeIn(legend),duration=.4)
        self.note('Một seed: không error bar. Nhiều seed: trung bình ± SD, không phải CI 95%.')
        self.end_part(45)

    def _grid(self):
        self.begin_part('04_grid', 'Khi KAN tăng lưới và tiếp tục học',
                        'Đường train/test dùng một seed cố định (seed 42 ở bản chính thức)',
                        'Nguồn: demo bố cục' if self.demo else 'Nguồn: CSV · run ID theo từng G')
        if len(self.curve)<2:
            self.add(card('Chưa đủ lịch cùng seed', 'Cần ít nhất hai mức G\nvà test RMSE tương ứng.',width=8))
            self.end_part(30); return
        ys = [p[f] for p in self.curve for f in ('train_rmse_mean','test_rmse_mean')]
        xs = list(range(len(self.curve)))
        chart, pos = self.chart(xs,ys,'G theo thứ tự giai đoạn',
                                x_labels={i:str(p['G']) for i,p in enumerate(self.curve)})
        self.play_scaled(Create(chart),duration=1)
        for field,color in [('train_rmse_mean',PRIMARY_BLUE),('test_rmse_mean',KAN_TEAL)]:
            line = VMobject(color=color,stroke_width=3)
            line.set_points_as_corners([pos(i,p[field]) for i,p in enumerate(self.curve)])
            dots = VGroup(*[Dot(pos(i,p[field]),radius=.065,color=color) for i,p in enumerate(self.curve)])
            self.play_scaled(Create(line),FadeIn(dots),duration=1.3)
        details = '\n'.join(f'G={p["G"]}: {p["steps"]} bước' for p in self.curve)
        self.play_scaled(FadeIn(card('NGÂN SÁCH TÍCH LŨY',details,width=3.25,height=3.2)
                                 .move_to(RIGHT*4.7)),duration=.7)
        self.add(label('Xanh dương: train\nXanh ngọc: test',17,width=3.1)
                 .move_to(RIGHT*4.7+DOWN*2.18))
        self.note('G và số bước cùng tăng: đường này chưa tách tác động riêng của G.')
        self.end_part(30)

    def _time(self):
        self.begin_part('05_time', 'Sai số và thời gian ghi nhận',
                        f'Cặp cùng 45 tham số, mốc {self.steps} bước tối ưu',
                        'Nguồn: demo bố cục' if self.demo else 'Nguồn: time_s trong CSV + metadata timing')
        timing = self.data.get('timing',{})
        verified = (timing.get('comparable') is True and timing.get('scope')
                    and timing.get('environment_id'))
        if not self.demo and not verified:
            self.add(card('Chờ xác nhận cách đo',
                          'Cần cùng máy/thiết bị\nvà cùng phạm vi timing.\n\nChưa kết luận nhanh hơn.',
                          width=8.5,height=3.3))
        elif self.comparison:
            y_bounds = [v for p in self.comparison for v in
                        (p['test_rmse_mean'],max(0,p['test_rmse_mean']-(p['test_rmse_std'] or 0)),
                         p['test_rmse_mean']+(p['test_rmse_std'] or 0))]
            chart,pos = self.chart([p['time_s_mean'] for p in self.comparison], y_bounds,
                                   'Thời gian tích lũy (giây)')
            self.play_scaled(Create(chart),duration=1)
            self.play_scaled(FadeIn(self.markers(self.comparison,pos,x_field='time_s_mean')),duration=1)
            text = ('Số giây là dữ liệu giả\nđể kiểm bố cục.' if self.demo else
                    'CPU, 1 thread\nHọc + refine\nChấm train/val\nKhông gồm test\nCó tải nền')
            self.add(card('PHẠM VI ĐO',text,width=3.25,height=3.2).move_to(RIGHT*4.7))
            self.add(label('● KAN\n■ MLP SiLU / ▲ Tanh',17,width=3.1)
                     .move_to(RIGHT*4.7+DOWN*2.18))
        else:
            self.add(card('Chưa có cặp cùng ngân sách','Nhận đủ checkpoint\ntrước khi so thời gian.',width=8))
        self.note('Thời gian có tải nền; không xếp hạng tốc độ tổng quát.' if not self.demo
                  else 'So cả sai số và chi phí; số tham số không thay thế phép đo thời gian.')
        self.end_part(25)

    def _paper(self):
        self.begin_part('06_paper', 'Nhóm tái lập đến đâu?',
                        'Đối chiếu thiết lập; chưa suy ra mức chênh sai số với tác giả',
                        'Nguồn: Liu et al., KAN v5, §3.1; experiment_spec.md')
        paper = card('BÀI BÁO GỐC', '5 hàm minh họa\nG lớn nhất: 1.000\n1.800 bước LBFGS',
                     width=5.3,height=3.2).shift(LEFT*2.9)
        actual_g = max((p['G'] for p in self.curve),default=None)
        actual_steps = max((p['steps'] for p in self.curve),default=None)
        scope = 'KẾ HOẠCH THU NHỎ' if self.demo else 'DỮ LIỆU ĐÃ NHẬN'
        body = ('1 hàm cốt lõi\nG dự kiến tới 50\n1.000 outer steps' if self.demo else
                f'1 hàm cốt lõi\nG có dữ liệu: {actual_g or "chưa đủ"}\nMốc cuối: {actual_steps or "chưa đủ"}')
        group = card(scope,body,width=5.3,height=3.2,color=KAN_TEAL).shift(RIGHT*2.9)
        self.play_scaled(FadeIn(paper),FadeIn(group),duration=1.2)
        self.note('Không tái lập toàn bộ bài báo. Số đọc từ hình phải ghi rõ là ước lượng.')
        self.end_part(25)

    def _limits(self):
        self.begin_part('07_limits', 'Những giới hạn cần giữ trong kết luận',
                        'Kết quả chỉ có ý nghĩa trong điều kiện đã kiểm tra',
                        'Nguồn: thiết kế nhóm; đối chiếu Chương 4–5')
        counts = sorted({p['n_seeds'] for p in self.data['scaling_points']})
        last = ('Chờ các lần lặp thật\nđể đánh giá biến thiên.' if self.demo else
                '3 seed: cặp 45P\n1 seed: MLP khác\nSD gồm dữ liệu\nvà khởi tạo.')
        cards = VGroup(card('DỮ LIỆU', 'Hàm tổng hợp\nkhông nhiễu; chưa đo\nngoại suy hay dữ liệu thật.',width=3.8,height=3.3),
                       card('PHẠM VI', 'Một panel chính\nvà ngân sách thu nhỏ;\nchưa bao phủ bài báo.',width=3.8,height=3.3,color=MLP_AMBER),
                       card('ĐỘ ỔN ĐỊNH',last,width=3.8,height=3.3,color=KAN_TEAL))
        cards.arrange(RIGHT,buff=.3)
        self.play_scaled(*[FadeIn(c,shift=UP*.15) for c in cards],duration=1.1)
        self.note('Chưa đủ căn cứ để khẳng định KAN luôn tốt hơn MLP.')
        self.end_part(20)

    def _conclusion(self):
        self.begin_part('08_conclusion', 'Kết luận trong phạm vi thực nghiệm',
                        'Chọn mô hình theo độ chính xác, dung lượng và chi phí',
                        'Nguồn: KAN v5; mã nhóm github.com/bphong-cyrus/KAN-project')
        if self.demo:
            title,body = 'KHUNG CẢNH ĐÃ SẴN SÀNG', 'Chờ CSV chính thức\nđể điền nhận xét thực nghiệm.'
        else:
            kan = next((p for p in self.comparison if p['model']=='KAN' and p['params']==45),None)
            mlp = next((p for p in self.comparison if p['config_id']=='mlp_d2_w11' and p['params']==45),None)
            title = f'MỐC {self.steps} BƯỚC · CẶP 45 THAM SỐ'
            if kan and mlp:
                observation = ('MLP có trung bình sai số thấp hơn ở cặp này.'
                               if mlp['test_rmse_mean'] < kan['test_rmse_mean'] else
                               'KAN có trung bình sai số thấp hơn ở cặp này.'
                               if kan['test_rmse_mean'] < mlp['test_rmse_mean'] else
                               'Trung bình sai số bằng nhau ở cặp này.')
                body = (f'KAN: {number(kan["test_rmse_mean"])} ± {number(kan["test_rmse_std"] or 0)}\n'
                        f'MLP: {number(mlp["test_rmse_mean"])} ± {number(mlp["test_rmse_std"] or 0)}\n'
                        f'Test RMSE qua {kan["n_seeds"]} seed\n{observation}')
            else:
                body = 'Chưa có đủ cặp trọng tâm\nđể đưa nhận xét định lượng.'
        self.play_scaled(FadeIn(card(title,body,width=10,height=3.2,color=KAN_TEAL)),duration=1)
        self.note('Nhận xét định lượng cần được nhóm rà soát trước khi ghép lời đọc.')
        self.end_part(10)

    def _manifest(self,path):
        output = REPO_ROOT/'Manim/media'
        output.mkdir(parents=True,exist_ok=True)
        suffix = '_quick' if self.factor != 1 else ''
        info = {'mode':self.data['_mode'], 'summary':str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
                'summary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'source_csv':self.data.get('source_csv'), 'data_code_commit':self.data.get('code_commit'),
                'duration_s':round(self.renderer.time,3),'fps':config.frame_rate,
                'width':config.pixel_width,'height':config.pixel_height,
                'focus_steps':self.steps,'max_iter':self.max_iter,'audio':False,
                'run_ids':sorted({r for p in self.data['scaling_points'] for r in p['run_ids']}),
                'sections':self.timings,'out_of_frame_sections':sorted(set(self.layout_issues)),
                'math_backend':'MathTex' if shutil.which('latex') and shutil.which('dvisvgm') else 'generated_mathtext_svg'}
        info.update(scene_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    source_csv_sha256=self.data.get('source_csv_sha256'),
                    timing=self.data.get('timing'), overview_seed=42)
        (output/f'tv4_scene03_{self.data["_mode"]}{suffix}_manifest.json').write_text(
            json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        if self.layout_issues:
            raise ValueError(f'Có đối tượng vượt khung hình: {self.layout_issues}')
