"""Parse official Anime4K CNN GLSL shaders (bloc97/Anime4K, MIT) into PyTorch
state dicts, and print layer specs.

The Anime4K v3.2/v4 CNN shaders express each conv layer as a sum of
`mat4(...) * go_p(dx, dy)` terms (GLSL column-major mat constructor, M*v
product: weight[out][in_k] = arg[k*4 + out]) with relu-split inputs
(max(v,0) / max(-v,0) macros) and a final `vec4(...)` bias, followed by a
Depth-to-Space (pixel-shuffle x2) pass with a bilinear residual of MAIN.

Usage:
    python scripts/convert_anime4k_glsl.py Anime4K_Upscale_CNN_x2_M.glsl anime4k_m.pth
"""

import json
import re
import sys


def _float(tok):
    tok = tok.strip()
    if tok.startswith('0x') or tok.startswith('-0x'):
        return float.fromhex(tok)
    return float(tok)


def _nums(text):
    return [_float(t) for t in re.findall(r'[-+]?(?:0[xX][0-9a-fA-F]+(?:[pP][-+]?\d+)?|\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)', text)]


def parse_shader(path):
    src = open(path).read()
    # strip comments to avoid //DESC noise inside parsing? keep //! directives
    blocks = []
    cur = None
    for raw in src.splitlines():
        line = raw.strip()
        if line.startswith('//!DESC'):
            desc = line[7:].strip()
            if 'Depth-to-Space' in desc:
                cur = {'desc': desc, 'kind': 'shuffle', 'sources': [], 'taps': {}, 'point': {}, 'macros': {}}
            else:
                cur = {'desc': desc, 'taps': {}, 'point': {}, 'bias': None, 'macros': {}}
            continue
        if cur is None:
            continue
        if line.startswith('//!BIND'):
            cur.setdefault('binds', []).append(line[7:].strip())
        elif line.startswith('//!SAVE'):
            cur['save'] = line[7:].strip()
        elif line.startswith('//!WIDTH') and '2 *' in line:
            cur['upscale_pass'] = True
        elif line.startswith('#define go_') or line.startswith('#define g_'):
            name = line.split()[1].split('(')[0]
            flat = line.replace(' ', '')
            m = re.search(r'(\w+)_tex(?:Off)?', line)
            if m:
                if 'max(-' in flat:
                    mode = -1  # max(-v, 0): negative part
                elif 'max(' in flat:
                    mode = 1  # max(v, 0): positive part
                else:
                    mode = 0  # raw sample (MAIN input, no relu)
                cur['macros'][name] = (m.group(1), mode)
        elif 'result +=' in line or 'result =' in line:
            body = line.split('+=', 1)[1] if '+=' in line else line.split('=', 1)[1]
            body = body.rstrip(';').strip()
            m_tap = re.match(r'mat4\((.*?)\)\s*\*\s*(go_\d+)\(\s*([-\d.]+f?)\s*,\s*([-\d.]+f?)\s*\)$', body)
            m_point = re.match(r'mat4\((.*?)\)\s*\*\s*(g_\d+)$', body)
            m_bias = re.match(r'vec4\((.*?)\)$', body)
            if m_tap:
                vals = _nums(m_tap.group(1))
                assert len(vals) == 16, (cur['desc'], len(vals))
                dx = _float(m_tap.group(3).rstrip('f'))
                dy = _float(m_tap.group(4).rstrip('f'))
                cur['taps'].setdefault((int(dx), int(dy)), {})[m_tap.group(2)] = vals
            elif m_point:
                vals = _nums(m_point.group(1))
                assert len(vals) == 16, (cur['desc'], len(vals))
                cur['point'][m_point.group(2)] = vals
            elif m_bias:
                vals = _nums(m_bias.group(1))
                assert len(vals) == 4, (cur['desc'], vals)
                cur['bias'] = vals
            else:
                raise ValueError(f'unparsed line in {cur.get("desc")}: {line[:120]}')
        elif line.startswith('//!DESC') and 'Depth-to-Space' in line:
            cur = {'desc': line[7:].strip(), 'kind': 'shuffle', 'sources': []}
            continue
        elif cur is not None and cur.get('kind') == 'shuffle':
            for m in re.finditer(r'(\w+)_tex\(', line):
                if m.group(1) != 'MAIN' and m.group(1) not in cur['sources']:
                    cur['sources'].append(m.group(1))
            if line.startswith('}') or 'return vec4' in line:
                cur['style'] = 'gray' if len(cur['sources']) == 1 else 'rgb'
                blocks.append(cur)
                cur = None
            continue
        elif line.startswith('vec4 hook') or line.startswith('return') or line.startswith('}'):
            if cur.get('bias') is not None and cur.get('save') and (cur['taps'] or cur['point']):
                blocks.append(cur)
                cur = None
    return blocks


def layers_to_state_dict(blocks):
    """Convert parsed conv blocks into torch conv weights keyed by the SAVE
    texture name (the DAG wiring is self-describing), plus a wiring spec.

    Channel layout: every macro source (in macro-declaration order g_0, g_1, ...)
    contributes 4 input channels: [pos_0..pos_3, neg_0..neg_3] per source, i.e.
    in-channel index = slot * 4 + k where slot = macro order.
    weight[out][slot*4 + k][dy+1][dx+1] = arg[k*4 + out]
    """
    import torch

    sd = {}
    spec = []
    for bi, blk in enumerate(blocks):
        macros = blk['macros']
        slot_of = {}
        for name in sorted(macros.keys(), key=lambda s: int(s.split('_')[1])):
            slot_of[name] = len(slot_of)
        save = blk['save']
        bias = torch.tensor(blk['bias'], dtype=torch.float32)
        sd[f'convs.{save}.bias'] = bias
        entry = {'save': save, 'binds': blk.get('binds', []),
                 'macros': [list(macros[f'g_{i}' if f'g_{i}' in macros else f'go_{i}'])
                            for i in range(len(slot_of))]}
        if blk['taps']:
            max_abs = max(max(abs(dx), abs(dy)) for dx, dy in blk['taps'])
            ksize = 2 * max_abs + 1
            n_in = len(slot_of) * 4
            w = torch.zeros(4, n_in, ksize, ksize, dtype=torch.float32)
            for (dx, dy), parts in blk['taps'].items():
                for macro, vals in parts.items():
                    slot = slot_of[macro]
                    for o in range(4):
                        for k in range(4):
                            w[o, slot * 4 + k, dy + ksize // 2, dx + ksize // 2] = vals[k * 4 + o]
            sd[f'convs.{save}.weight'] = w
            entry['k'] = ksize
            entry['kind'] = 'conv'
        else:
            n_in = len(slot_of) * 4
            w = torch.zeros(4, n_in, 1, 1, dtype=torch.float32)
            for macro, vals in blk['point'].items():
                slot = slot_of[macro]
                for o in range(4):
                    for k in range(4):
                        w[o, slot * 4 + k, 0, 0] = vals[k * 4 + o]
            sd[f'convs.{save}.weight'] = w
            entry['k'] = 1
            entry['kind'] = '1x1'
        spec.append(entry)
    return sd, spec


def main():
    path, out = sys.argv[1], sys.argv[2]
    blocks = parse_shader(path)
    conv_blocks = [b for b in blocks if b.get('kind') != 'shuffle']
    shuffles = [b for b in blocks if b.get('kind') == 'shuffle']
    print(f'{len(conv_blocks)} conv blocks, shuffle={[(s["style"], s["sources"]) for s in shuffles]}')
    for b in conv_blocks:
        n_src = len(b['macros'])
        kind = 'conv' if b['taps'] else '1x1'
        print(f"  {kind:<4} bind={b.get('binds')} save={b.get('save')} sources={n_src}")
    sd, spec = layers_to_state_dict(conv_blocks)
    import torch
    payload = {'state_dict': sd, 'spec': spec}
    if shuffles:
        payload['shuffle'] = {'style': shuffles[0]['style'], 'sources': shuffles[0]['sources']}
    torch.save(payload, out)
    total = sum(v.numel() for v in sd.values())
    print(f'wrote {out}: {total} params')


if __name__ == '__main__':
    main()
