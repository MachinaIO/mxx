"""Constrain operational decoder premises to the parent's published lane output.

Trapdoor preimage sampling can admit distinct valid outputs. Quantify over valid
witnesses of the actual published output, rather than every arbitrary valid output.
"""
import re

LANES = {'97': (132, 250), '98': (181, 250), '99': (187, 250),
         '100': (193, 2000), '103': (195, 2000), '104': (134, 250),
         '353': (197, 270)}

def published_lane_outputs(ty, decoder):
    if '.inputs oo wo' not in ty:
        return ty
    lane, count = LANES[decoder]
    index = 'jcol * 5 + jp' if decoder == '353' else 'jm * 250 + jk * 125 + jcol * 5 + jp'
    output = f'Stage_obfuscate.parallel_generatedRoot_100.w_{lane}_0 cL ⟨{index}, by omega⟩'
    ty = re.sub(r'\{oo : _\}\s*', '', ty)
    return ty.replace('.inputs oo wo', '.inputs (' + output + ') wo')
