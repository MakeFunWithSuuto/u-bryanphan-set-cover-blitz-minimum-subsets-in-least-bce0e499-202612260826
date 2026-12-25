import os

_BITS = [1 << i for i in range(64)]
_BIT_TO_IDX = {1 << i: i for i in range(64)}
_E_MSB_TO_IDX = {0x80 << (i << 3): i for i in range(40)}
_S_MSB_TO_IDX = {0x80 << (i << 3): i for i in range(64)}
_SUB_SHIFTS = [i << 3 for i in range(64)]
_MSB_BITS = [0x80 << (i << 3) for i in range(64)]


def _solve_component(rem, subs, u, elem_cov=None):
    nm = len(subs)
    if nm == 0:
        return 0
    if subs[0] == rem:
        return 1

    bits = _BITS
    bit_to_idx = _BIT_TO_IDX

    elems = []
    t = rem
    while t:
        b = t & -t
        elems.append(bit_to_idx[b])
        t ^= b
    nu = len(elems)
    if nu == 0:
        return 0

    if elem_cov is None:
        subs.sort(key=int.bit_count, reverse=True)
        if subs[0] == rem:
            return 1
        elem_cov = [0] * u
        for i, s in enumerate(subs):
            sb = bits[i]
            t = s
            while t:
                b = t & -t
                elem_cov[bit_to_idx[b]] |= sb
                t ^= b

    elem_cov_list = [None] * u
    rarest_e = elems[0]
    rarest_deg = 100
    max_deg = 0
    for e in elems:
        cm = elem_cov[e]
        cl = []
        while cm:
            sb = cm & -cm
            cl.append(bit_to_idx[sb])
            cm ^= sb
        elem_cov_list[e] = cl
        d = len(cl)
        if d < rarest_deg:
            rarest_deg = d
            rarest_e = e
        if d > max_deg:
            max_deg = d

    # Fast exact 2-cover check via rarest element
    for i in elem_cov_list[rarest_e]:
        need = rem ^ subs[i]
        for s in subs:
            if (s & need) == need:
                return 2

    # Fast upper bound 1: max-gain greedy
    g_rem = rem
    ub1 = 0
    while g_rem:
        best_s = 0
        best_g = 0
        for s in subs:
            g = (s & g_rem).bit_count()
            if g > best_g:
                best_g = g
                best_s = s
        g_rem &= ~best_s
        ub1 += 1
    if ub1 <= 3:
        return 3

    elems_by_deg = sorted(elems, key=lambda e: len(elem_cov_list[e]))

    # Fast upper bound 2: MRV-guided max-gain greedy
    g_rem = rem
    ub2 = 0
    pos = 0
    while g_rem:
        while not (g_rem & bits[elems_by_deg[pos]]):
            pos += 1
        e = elems_by_deg[pos]
        best_s = 0
        best_g = 0
        for i in elem_cov_list[e]:
            s = subs[i]
            g = (s & g_rem).bit_count()
            if g > best_g:
                best_g = g
                best_s = s
        g_rem &= ~best_s
        ub2 += 1
        if ub2 >= ub1:
            break

    ub = ub1 if ub1 <= ub2 else ub2
    if ub <= 3:
        return 3

    # Dual 1: Water-filling fractional LP dual (scale S = 60)
    S = 60
    w1 = [0] * u
    slack = [S] * nm
    active = rem
    while active:
        min_step = S
        for i in range(nm):
            sa = subs[i] & active
            if sa:
                st = slack[i] // sa.bit_count()
                if st < min_step:
                    min_step = st
                    if st == 0:
                        break
        if min_step > 0:
            old_active = active
            t = old_active
            while t:
                b = t & -t
                w1[bit_to_idx[b]] += min_step
                t ^= b
            for i in range(nm):
                sa = subs[i] & old_active
                if sa:
                    nsl = slack[i] - min_step * sa.bit_count()
                    slack[i] = nsl
                    if nsl == 0:
                        active &= ~subs[i]
        else:
            for e in elems_by_deg:
                b = bits[e]
                if not (active & b):
                    continue
                cl = elem_cov_list[e]
                inc = S
                for i in cl:
                    if slack[i] < inc:
                        inc = slack[i]
                        if inc == 0:
                            break
                if inc > 0:
                    w1[e] += inc
                    for i in cl:
                        nsl = slack[i] - inc
                        slack[i] = nsl
                        if nsl == 0:
                            active &= ~subs[i]
                else:
                    active ^= b
            break

    # Dual 2: Greedy independent-set packing in rarity order (values 0 or S)
    w2 = [0] * u
    used = 0
    lb2_cnt = 0
    for e in elems_by_deg:
        if not (used & bits[e]):
            w2[e] = S
            lb2_cnt += 1
            for i in elem_cov_list[e]:
                used |= subs[i]

    lb1 = (sum(w1) + S - 1) // S
    max_sz = subs[0].bit_count()
    lb_sz = (nu + max_sz - 1) // max_sz
    lb = 3
    if lb1 > lb:
        lb = lb1
    if lb2_cnt > lb:
        lb = lb2_cnt
    if lb_sz > lb:
        lb = lb_sz
    if lb >= ub:
        return ub

    # Pack 2 duals into 16-bit lanes: w1 | (w2 << 16)
    nb = (u + 7) >> 3
    w_packed = [w1[e] | (w2[e] << 16) for e in range(u)]
    dtabs = []
    for blk in range(nb):
        base = blk << 3
        end = base + 8
        if end > u:
            end = u
        if not ((rem >> base) & 255):
            dtabs.append([0])
            continue
        tab = [0]
        for wb in w_packed[base:end]:
            tab = tab + [x + wb for x in tab]
        dtabs.append(tab)
    while len(dtabs) < 5:
        dtabs.append([0])
    d0, d1, d2, d3, d4 = dtabs

    dual_lane_ones = 1 | (1 << 16)
    dual_msb = 0x8000 | (0x8000 << 16)
    dual_add = [(32767 - d * S) * dual_lane_ones for d in range(ub + 2)]
    dual_add2 = dual_add[2]

    # 5-byte intersection table cov_tab for O(1) d=1 and lean d=2 leaves
    all_active_subs = (1 << nm) - 1
    ctabs = []
    for blk in range(nb):
        base = blk << 3
        end = base + 8
        if end > u:
            end = u
        if not ((rem >> base) & 255):
            ctabs.append([all_active_subs])
            continue
        tab = [all_active_subs]
        for ec in elem_cov[base:end]:
            tab = tab + [x & ec for x in tab]
        ctabs.append(tab)
    while len(ctabs) < 5:
        ctabs.append([all_active_subs])
    c0, c1, c2, c3, c4 = ctabs

    # Packed-Gain SWAR (8-bit lanes) + Packed-Degree SWAR (8-bit lanes)
    ones = 0
    init_gains = 0
    for i in range(nm):
        sh = i << 3
        ones |= 1 << sh
        init_gains |= subs[i].bit_count() << sh
    all_active_msb = ones << 7
    thresh_add = [(128 - t) * ones for t in range(max_sz + 2)]

    e_ones = 0
    init_degs = 0
    all_unc_msb = 0
    elem_dec_bit = {}
    for e in elems:
        sh = e << 3
        e_ones |= 1 << sh
        cl = elem_cov_list[e]
        init_degs |= len(cl) << sh
        all_unc_msb |= 0x80 << sh
        dec = 0
        for i in cl:
            dec |= 1 << (i << 3)
        elem_dec_bit[bits[e]] = dec

    sub_deg_dec = [0] * nm
    sub_unc_keep = [0] * nm
    for i, s in enumerate(subs):
        dd = 0
        um = 0
        t = s
        while t:
            b = t & -t
            sh = bit_to_idx[b] << 3
            dd |= 1 << sh
            um |= 0x80 << sh
            t ^= b
        sub_deg_dec[i] = dd
        sub_unc_keep[i] = all_unc_msb ^ um

    deg_thresh = [(128 + k) * e_ones for k in range(max_deg + 2)]
    D0 = deg_thresh[0]
    D1 = deg_thresh[1]
    D2 = deg_thresh[2]
    D3 = deg_thresh[3] if max_deg >= 3 else 0

    sub_cache = {0: 0}
    sub_bits = bits
    msb_bits = _MSB_BITS
    sub_shifts = _SUB_SHIFTS
    e_msb_to_idx = _E_MSB_TO_IDX
    s_msb_to_idx = _S_MSB_TO_IDX

    def can_cover_2(unc, unc_msb, degs, active_subs, max_g):
        if (D0 - degs) & unc_msb:
            return False
        h1 = (D1 - degs) & unc_msb
        if h1:
            e = e_msb_to_idx[h1 & -h1]
            cm = elem_cov[e] & active_subs
            unc2 = unc & ~subs[bit_to_idx[cm]]
            if not unc2:
                return True
            if unc2.bit_count() > max_g:
                return False
            a = active_subs & c0[unc2 & 255]
            if not a:
                return False
            a &= c1[(unc2 >> 8) & 255]
            if not a:
                return False
            a &= c2[(unc2 >> 16) & 255]
            if not a:
                return False
            a &= c3[(unc2 >> 24) & 255]
            return bool(a & c4[unc2 >> 32])

        h = (D2 - degs) & unc_msb
        if not h:
            h = (D3 - degs) & unc_msb
            if not h:
                k = 4
                while True:
                    h = (deg_thresh[k] - degs) & unc_msb
                    if h:
                        break
                    k += 1
        e = e_msb_to_idx[h & -h]
        cm = elem_cov[e] & active_subs
        a_subs = active_subs
        while cm:
            sb = cm & -cm
            cm ^= sb
            a_subs ^= sb
            unc2 = unc & ~subs[bit_to_idx[sb]]
            if not unc2:
                return True
            if unc2.bit_count() > max_g:
                continue
            a = a_subs & c0[unc2 & 255]
            if a:
                a &= c1[(unc2 >> 8) & 255]
                if a:
                    a &= c2[(unc2 >> 16) & 255]
                    if a:
                        a &= c3[(unc2 >> 24) & 255]
                        if a & c4[unc2 >> 32]:
                            return True
        return False

    def can_cover(unc, unc_msb, rem_cnt, d, gains, degs, active_subs, active_msb, max_g):
        while True:
            h_max = (gains + thresh_add[max_g]) & active_msb
            while not h_max:
                max_g -= 1
                if max_g == 0:
                    return False
                h_max = (gains + thresh_add[max_g]) & active_msb

            if max_g * d < rem_cnt:
                return False
            if d == 1:
                return max_g == rem_cnt

            c_max = h_max.bit_count()
            if c_max < d:
                if d * (max_g - 1) + c_max < rem_cnt:
                    return False
                t_other = c_max * max_g + (d - 1 - c_max) * (max_g - 1)
            else:
                t_other = (d - 1) * max_g

            min_g = rem_cnt - t_other
            if min_g >= max_g:
                dead_msb = active_msb ^ h_max
                if dead_msb:
                    active_msb = h_max
                    while dead_msb:
                        mb = dead_msb & -dead_msb
                        dead_msb ^= mb
                        idx_d = s_msb_to_idx[mb]
                        active_subs ^= sub_bits[idx_d]
                        degs -= sub_deg_dec[idx_d]
            elif min_g >= 2:
                alive_msb = (gains + thresh_add[min_g]) & active_msb
                dead_msb = active_msb ^ alive_msb
                if dead_msb:
                    active_msb = alive_msb
                    while dead_msb:
                        mb = dead_msb & -dead_msb
                        dead_msb ^= mb
                        idx_d = s_msb_to_idx[mb]
                        active_subs ^= sub_bits[idx_d]
                        degs -= sub_deg_dec[idx_d]

            if (D0 - degs) & unc_msb:
                return False

            h1 = (D1 - degs) & unc_msb
            if not h1:
                break

            forced_subs_mask = 0
            while h1:
                lb_e = h1 & -h1
                h1 ^= lb_e
                forced_subs_mask |= elem_cov[e_msb_to_idx[lb_e]] & active_subs
            fc = forced_subs_mask.bit_count()
            if fc > d:
                return False
            eff_all = 0
            fsm = forced_subs_mask
            while fsm:
                sb = fsm & -fsm
                fsm ^= sb
                i = bit_to_idx[sb]
                eff_all |= subs[i]
                unc_msb &= sub_unc_keep[i]
                active_subs ^= sb
                active_msb ^= msb_bits[i]
            eff_all &= unc
            unc ^= eff_all
            if not unc:
                return True
            d -= fc
            if d == 0:
                return False
            rem_cnt = unc.bit_count()
            if d == 1:
                if rem_cnt > max_g:
                    return False
                a = active_subs & c0[unc & 255]
                if not a:
                    return False
                a &= c1[(unc >> 8) & 255]
                if not a:
                    return False
                a &= c2[(unc >> 16) & 255]
                if not a:
                    return False
                a &= c3[(unc >> 24) & 255]
                return bool(a & c4[unc >> 32])
            ds = d0[unc & 255] + d1[(unc >> 8) & 255] + d2[(unc >> 16) & 255] + d3[(unc >> 24) & 255] + d4[unc >> 32]
            if (ds + dual_add[d]) & dual_msb:
                return False
            if d == 2:
                if rem_cnt > (max_g << 1):
                    return False
                return can_cover_2(unc, unc_msb, degs, active_subs, max_g)
            dec = sub_cache.get(eff_all)
            if dec is None:
                dec = 0
                tmp = eff_all
                while tmp:
                    b = tmp & -tmp
                    dec += elem_dec_bit[b]
                    tmp ^= b
                sub_cache[eff_all] = dec
            gains -= dec

        # Extra Gain-Level Bound when ceil(rem_cnt / d) < max_g
        t = (rem_cnt + d - 1) // d
        if t < max_g:
            need = rem_cnt - d * (t - 1)
            if need > 1:
                acc = ((gains + thresh_add[t]) & active_msb).bit_count()
                if acc < need:
                    lvl = t + 1
                    while acc < need and lvl <= max_g:
                        h = (gains + thresh_add[lvl]) & active_msb
                        if not h:
                            return False
                        acc += h.bit_count()
                        lvl += 1
                    if acc < need:
                        return False

        # O(1) SWAR MRV element selection (deg >= 2 guaranteed)
        h = (D2 - degs) & unc_msb
        if h:
            e = e_msb_to_idx[h & -h]
            best_deg = 2
        else:
            h = (D3 - degs) & unc_msb
            if h:
                e = e_msb_to_idx[h & -h]
                best_deg = 3
            else:
                k = 4
                while True:
                    h = (deg_thresh[k] - degs) & unc_msb
                    if h:
                        e = e_msb_to_idx[h & -h]
                        best_deg = k
                        break
                    k += 1

        best_cm = elem_cov[e] & active_subs
        d_next = d - 1
        d_add_next = dual_add[d_next]
        max_cov_next = d_next * max_g

        # Fast unrolled deg == 2
        if best_deg == 2:
            b1 = best_cm & -best_cm
            b2 = best_cm ^ b1
            i1 = bit_to_idx[b1]
            i2 = bit_to_idx[b2]
            g1 = (gains >> sub_shifts[i1]) & 0xFF
            g2 = (gains >> sub_shifts[i2]) & 0xFF
            if g1 < g2:
                i1, i2 = i2, i1
                b1, b2 = b2, b1
                g1, g2 = g2, g1

            eff1 = subs[i1] & unc
            u1 = unc ^ eff1
            if not u1:
                return True
            a_subs = active_subs ^ b1
            rc1 = rem_cnt - g1
            if rc1 <= max_cov_next:
                ds = d0[u1 & 255] + d1[(u1 >> 8) & 255] + d2[(u1 >> 16) & 255] + d3[(u1 >> 24) & 255] + d4[u1 >> 32]
                if not ((ds + d_add_next) & dual_msb):
                    if d_next == 2:
                        if can_cover_2(u1, unc_msb & sub_unc_keep[i1], degs, a_subs, max_g):
                            return True
                    else:
                        dec = sub_cache.get(eff1)
                        if dec is None:
                            dec = 0
                            tmp = eff1
                            while tmp:
                                b = tmp & -tmp
                                dec += elem_dec_bit[b]
                                tmp ^= b
                            sub_cache[eff1] = dec
                        if can_cover(u1, unc_msb & sub_unc_keep[i1], rc1, d_next, gains - dec, degs, a_subs, active_msb ^ msb_bits[i1], max_g):
                            return True

            a_degs = degs - sub_deg_dec[i1]
            eff2 = subs[i2] & unc
            rc2 = rem_cnt - g2
            if (eff2 & eff1) == eff2 or ((D0 - a_degs) & unc_msb) or rc2 > max_cov_next:
                return False
            u2 = unc ^ eff2
            if not u2:
                return True
            ds = d0[u2 & 255] + d1[(u2 >> 8) & 255] + d2[(u2 >> 16) & 255] + d3[(u2 >> 24) & 255] + d4[u2 >> 32]
            if (ds + d_add_next) & dual_msb:
                return False
            if d_next == 2:
                return can_cover_2(u2, unc_msb & sub_unc_keep[i2], a_degs, a_subs ^ b2, max_g)
            dec = sub_cache.get(eff2)
            if dec is None:
                dec = 0
                tmp = eff2
                while tmp:
                    b = tmp & -tmp
                    dec += elem_dec_bit[b]
                    tmp ^= b
                sub_cache[eff2] = dec
            return can_cover(u2, unc_msb & sub_unc_keep[i2], rc2, d_next, gains - dec, a_degs, a_subs ^ b2, active_msb ^ msb_bits[i1] ^ msb_bits[i2], max_g)

        # General deg >= 3
        cands = []
        cm = best_cm
        while cm:
            sb = cm & -cm
            i = bit_to_idx[sb]
            cands.append(((gains >> sub_shifts[i]) & 0xFF, i, sb))
            cm ^= sb
        cands.sort(reverse=True)

        tried_eff = []
        a_subs = active_subs
        a_msb = active_msb
        a_degs = degs
        for gi, i, sb in cands:
            eff = subs[i] & unc
            a_subs ^= sb
            a_msb ^= msb_bits[i]
            dominated = False
            for pe in tried_eff:
                if (eff & pe) == eff:
                    dominated = True
                    break
            if not dominated:
                rc1 = rem_cnt - gi
                if rc1 <= max_cov_next:
                    u1 = unc ^ eff
                    if not u1:
                        return True
                    ds = d0[u1 & 255] + d1[(u1 >> 8) & 255] + d2[(u1 >> 16) & 255] + d3[(u1 >> 24) & 255] + d4[u1 >> 32]
                    if not ((ds + d_add_next) & dual_msb):
                        if d_next == 2:
                            if can_cover_2(u1, unc_msb & sub_unc_keep[i], a_degs, a_subs, max_g):
                                return True
                        else:
                            dec = sub_cache.get(eff)
                            if dec is None:
                                dec = 0
                                tmp = eff
                                while tmp:
                                    b = tmp & -tmp
                                    dec += elem_dec_bit[b]
                                    tmp ^= b
                                sub_cache[eff] = dec
                            if can_cover(u1, unc_msb & sub_unc_keep[i], rc1, d_next, gains - dec, a_degs, a_subs, a_msb, max_g):
                                return True
                tried_eff.append(eff)
            a_degs -= sub_deg_dec[i]
            if (D0 - a_degs) & unc_msb:
                return False

        return False

    for limit in range(lb, ub):
        if can_cover(rem, all_unc_msb, nu, limit, init_gains, init_degs, all_active_subs, all_active_msb, max_sz):
            return limit
    return ub


def solve_instance(u, masks):
    full = (1 << u) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    forced = 0
    rem = full
    bits = _BITS
    bit_to_idx = _BIT_TO_IDX
    first_pass = True
    subs = masks
    kept_cov = None

    while rem:
        if first_pass:
            uniq = [m for m in set(subs) if m]
            first_pass = False
        else:
            uniq = list({s & rem for s in subs if s & rem})
        if not uniq:
            return -1
        uniq.sort(key=int.bit_count, reverse=True)
        if uniq[0] == rem:
            return forced + 1

        # Fast subset dominance via element-cover intersection
        kept_cov = [0] * u
        dom_free = []
        k_idx = 0
        for s in uniq:
            b = s & -s
            cand = kept_cov[bit_to_idx[b]]
            if cand:
                t = s ^ b
                while t and cand:
                    b2 = t & -t
                    cand &= kept_cov[bit_to_idx[b2]]
                    t ^= b2
                if cand:
                    continue
            sb = bits[k_idx]
            k_idx += 1
            dom_free.append(s)
            t = s
            while t:
                b2 = t & -t
                kept_cov[bit_to_idx[b2]] |= sb
                t ^= b2
        subs = dom_free

        # Forced subset rule (unique coverer)
        once = 0
        twice = 0
        for s in subs:
            twice |= once & s
            once |= s
        unique_elems = once & ~twice
        if unique_elems:
            for s in subs:
                if s & unique_elems:
                    rem &= ~s
                    forced += 1
                    unique_elems &= ~s
                    if not unique_elems:
                        break
            if not rem:
                return forced
            continue

        # Element dominance rule reusing kept_cov
        e_list = []
        t = rem
        while t:
            b = t & -t
            cm = kept_cov[bit_to_idx[b]]
            e_list.append((cm.bit_count(), cm, b))
            t ^= b
        e_list.sort()
        kept_e_covs = []
        drop_mask = 0
        for _, cm, b in e_list:
            for kc in kept_e_covs:
                if (kc & cm) == kc:
                    drop_mask |= b
                    break
            else:
                kept_e_covs.append(cm)
        if drop_mask:
            rem &= ~drop_mask
            continue
        break

    if not rem:
        return forced

    # Connected components decomposition
    total = forced
    left = rem
    rem_subs = subs
    while left:
        comp = left & -left
        while True:
            nxt = comp
            for s in rem_subs:
                if s & nxt:
                    nxt |= s
            if nxt == comp:
                break
            comp = nxt
        if comp == left:
            total += _solve_component(comp, rem_subs, u, kept_cov if left == rem else None)
            break
        c_subs = []
        o_subs = []
        for s in rem_subs:
            if s & comp:
                c_subs.append(s)
            else:
                o_subs.append(s)
        total += _solve_component(comp, c_subs, u, None)
        left ^= comp
        rem_subs = o_subs

    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if not files:
        return
    files.sort()
    fname = files[0]
    in_path = in_dir + "/" + fname
    out_path = out_dir + "/" + fname[:-3] + ".out"

    fd = os.open(in_path, os.O_RDONLY)
    chunks = []
    while True:
        buf = os.read(fd, 131072)
        if not buf:
            break
        chunks.append(buf)
    os.close(fd)
    raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)

    nums = list(map(int, raw.split()))
    idx = 0
    t_cases = nums[idx]
    idx += 1
    bits = _BITS
    out = []
    for _ in range(t_cases):
        u = nums[idx]
        m = nums[idx + 1]
        idx += 2
        masks = []
        for _ in range(m):
            k = nums[idx]
            idx += 1
            mask = 0
            end = idx + k
            while idx < end:
                mask |= bits[nums[idx]]
                idx += 1
            masks.append(mask)
        out.append(str(solve_instance(u, masks)))

    payload = ("\n".join(out) + "\n").encode("ascii")
    ofd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(ofd, payload)
    os.close(ofd)


if __name__ == "__main__":
    main()
    os._exit(0)



