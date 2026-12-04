"""Generate vector formulas for machines without a LaTeX/dvisvgm installation.

These SVGs are generated from math expressions, never cropped from the paper.
The scene prefers MathTex when the standard TeX toolchain is available.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
from matplotlib import rc_context
from matplotlib.mathtext import math_to_image

FORMULAS = {
    'target': r'f(x_1,x_2)=\exp(\sin(\pi x_1)+x_2^2)',
    'rmse': r'\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2}',
}

if __name__ == '__main__':
    with rc_context({'svg.fonttype': 'path', 'mathtext.fontset': 'cm'}):
        for name, expression in FORMULAS.items():
            path = Path(__file__).parent / f'{name}.svg'
            math_to_image('$' + expression + '$', path,
                          format='svg', color='white', dpi=150)
            # SVGMobject recolors paths, including Matplotlib's opaque page patch.
            # Remove that page rectangle so white glyphs remain on the dark scene.
            ET.register_namespace('', 'http://www.w3.org/2000/svg')
            ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
            tree = ET.parse(path)
            for parent in tree.iter():
                for child in list(parent):
                    if child.get('id') == 'patch_1' or child.tag.endswith('metadata'):
                        parent.remove(child)
            tree.write(path, encoding='utf-8', xml_declaration=True)
