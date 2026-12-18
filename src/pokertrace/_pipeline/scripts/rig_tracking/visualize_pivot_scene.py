"""Diagnostic 3D view (2026-10-11): put the pivot-calibration rig tracking, the
camera-seen tabletop, and the Polycam-registered scene in ONE world-space plot.

The scalar checks disagree about where the tabletop is: the tag board (camera-1
PnP, extrinsics-free) reads ~36mm BELOW scene/table_plane.json, while the
registered scan's own tabletop sits flush with that plane. Something between
the camera tracking and the Polycam registration is shifted. This renders all of
it together so the offset is visible rather than inferred:

  * the registered Polycam scan and the plush template (the scan's world)
  * scene/table_plane.json as a plane
  * the tag-board corners from camera PnP (the cameras' world -- the board is
    paper lying flat ON the real table, so it marks the true tabletop)
  * the p1/p2 pivot recordings: rig_center track, and the tip track at the
    calipered lever arm (the tip rested on the real tabletop throughout)
  * optionally the c10 poke session's rig track and contact points

Self-contained HTML (three.js is vendored, no network).
"""
import argparse
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      '..', 'multimodal_sync', 'vendor', 'three-0.128.0.min.js')

# Caliper 2026-10-11: top-lines-of-markers -> cap bottom 149.0mm, cap bottom ->
# tactile lowest point 4.7mm, minus the tag-centre-to-top-line axial offset
# (25mm tile, 45deg tilt -> 8.84mm; CAD puts the tile's top edge at the mount's
# top face, z=17.0mm, with the tag centre at 8.161mm).
CALIPER_OFFSET_M = (149.0 + 4.7 - 8.84) / 1000.0


def b64(arr):
    return base64.b64encode(np.asarray(arr, dtype=np.float32).tobytes()).decode('ascii')


def load_obj(path, max_verts=None):
    verts, tris = [], []
    for line in open(path):
        if line.startswith('v '):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(p.split('/')[0]) - 1 for p in line.split()[1:4]]
            tris.append(idx)
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=np.int32)


def board_corners_world(session_dir, package_dir, stride=15):
    """Tag-board corners in world coordinates from camera-1 PnP only."""
    import cv2
    from single_tag_pose import apply_generator_canonical_correction, build_object_points
    from rig_center_spread import load_session

    meta, records = load_session(session_dir)
    world = [s for s in meta if len(s) == 12 and s.isdigit()][0]
    K = np.asarray(meta[world]['color_intrinsics'], dtype=np.float64)
    D = np.asarray(meta[world]['dist_coeffs'], dtype=np.float64)
    obj = build_object_points(0.064).astype(np.float64)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        cv2.aruco.DetectorParameters())

    pts = []
    for rec in records[::stride]:
        img = cv2.imread(os.path.join(session_dir, rec['image_paths'][world]))
        if img is None:
            continue
        corners, ids, _ = detector.detectMarkers(img)
        if ids is None:
            continue
        for mc, mid in zip(corners, ids.flatten()):
            if int(mid) not in (10, 11, 12, 13):
                continue
            p = apply_generator_canonical_correction(mc.reshape(4, 2).astype(np.float64))
            ok, rvec, tvec = cv2.solvePnP(obj, p, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                R, _ = cv2.Rodrigues(rvec)
                pts.append((R @ obj.T).T + tvec.flatten())
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def plane_quad(package_dir, half=0.35):
    plane = json.load(open(os.path.join(package_dir, 'scene', 'table_plane.json')))
    n = np.asarray(plane['normal'], dtype=float)
    nn = np.linalg.norm(n)
    n = n / nn
    d = float(plane['d']) / nn
    origin = -d * n
    basis = np.linalg.svd(n.reshape(3, 1))[0][:, 1:]
    u, v = basis[:, 0], basis[:, 1]
    corners = np.array([origin - half * u - half * v, origin + half * u - half * v,
                        origin + half * u + half * v, origin - half * u + half * v])
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return corners, tris


HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#15151a;font-family:sans-serif}
#c{position:absolute;inset:0}
#hud{position:absolute;top:8px;left:8px;color:#eee;background:rgba(0,0,0,.65);
padding:10px 14px;border-radius:6px;font-size:13px;line-height:1.6;max-width:460px}
.s{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px}
label{cursor:pointer;display:block}
</style></head><body><div id="c"></div><div id="hud">__HUD__</div>
<script>__THREE__</script>
<script>
const LAYERS = __LAYERS__;
const scene=new THREE.Scene();
const cam=new THREE.PerspectiveCamera(45,innerWidth/innerHeight,0.01,100);
const rnd=new THREE.WebGLRenderer({antialias:true});
rnd.setSize(innerWidth,innerHeight);rnd.setPixelRatio(devicePixelRatio);
document.getElementById('c').appendChild(rnd.domElement);
scene.add(new THREE.AmbientLight(0xffffff,0.75));
const dl=new THREE.DirectionalLight(0xffffff,0.6);dl.position.set(1,2,1);scene.add(dl);
function dec(b){const s=atob(b);const u=new Uint8Array(s.length);
for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Float32Array(u.buffer);}
const objs={};let all=[];
for(const L of LAYERS){
  const pos=dec(L.xyz);let o;
  if(L.type==='mesh'){
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.BufferAttribute(pos,3));
    const idx=new Uint32Array(dec(L.idx).length);const fi=dec(L.idx);
    for(let i=0;i<fi.length;i++)idx[i]=fi[i];
    g.setIndex(new THREE.BufferAttribute(idx,1));g.computeVertexNormals();
    o=new THREE.Mesh(g,new THREE.MeshLambertMaterial({color:L.color,transparent:L.opacity<1,
      opacity:L.opacity,side:THREE.DoubleSide,depthWrite:L.opacity>=1}));
  }else{
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.BufferAttribute(pos,3));
    o=new THREE.Points(g,new THREE.PointsMaterial({color:L.color,size:L.size}));
  }
  o.visible=L.visible!==false;scene.add(o);objs[L.name]=o;
  for(let i=0;i<pos.length;i+=3)all.push([pos[i],pos[i+1],pos[i+2]]);
}
const c0=all.reduce((a,p)=>[a[0]+p[0]/all.length,a[1]+p[1]/all.length,a[2]+p[2]/all.length],[0,0,0]);
let R=0;for(const p of all)R=Math.max(R,Math.hypot(p[0]-c0[0],p[1]-c0[1],p[2]-c0[2]));
const tgt=new THREE.Vector3(c0[0],c0[1],c0[2]);
let az=0.6,el=0.5,dist=R*2.6;
function upd(){cam.position.set(tgt.x+dist*Math.cos(el)*Math.sin(az),
 tgt.y+dist*Math.sin(el),tgt.z+dist*Math.cos(el)*Math.cos(az));cam.lookAt(tgt);}
upd();
let drag=null;
rnd.domElement.addEventListener('mousedown',e=>drag={x:e.clientX,y:e.clientY,b:e.button});
addEventListener('mouseup',()=>drag=null);
addEventListener('mousemove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
 if(drag.b===0){az-=dx*0.006;el=Math.max(-1.5,Math.min(1.5,el+dy*0.006));}
 else{const s=dist*0.0015;const r=new THREE.Vector3().subVectors(cam.position,tgt);
  const rt=new THREE.Vector3().crossVectors(new THREE.Vector3(0,1,0),r).normalize();
  const u2=new THREE.Vector3().crossVectors(r,rt).normalize();
  tgt.addScaledVector(rt,dx*s);tgt.addScaledVector(u2,-dy*s);}
 drag={x:e.clientX,y:e.clientY,b:drag.b};upd();});
rnd.domElement.addEventListener('wheel',e=>{e.preventDefault();
 dist*=Math.exp(e.deltaY*0.0012);upd();},{passive:false});
rnd.domElement.addEventListener('contextmenu',e=>e.preventDefault());
document.querySelectorAll('input[type=checkbox]').forEach(cb=>{
 cb.addEventListener('change',()=>{if(objs[cb.dataset.l])objs[cb.dataset.l].visible=cb.checked;});});
addEventListener('resize',()=>{cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();
 rnd.setSize(innerWidth,innerHeight);});
(function loop(){requestAnimationFrame(loop);rnd.render(scene,cam);})();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True)
    parser.add_argument('--poke-session', required=True)
    parser.add_argument('--pivot', nargs='+', required=True,
                        help='Pivot session dirs (p1 p2).')
    parser.add_argument('--scan', default=None, help='Registered world-frame scan OBJ.')
    parser.add_argument('--offset-m', type=float, default=CALIPER_OFFSET_M)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    import fit_lever_arm_pivot as flap
    from rig_height_audit import table_height_fn, load_shipped

    height, tmpl_verts = table_height_fn(args.package)
    layers, hud = [], []

    def add_points(name, xyz, color, size=0.004, visible=True, note=''):
        if len(xyz) == 0:
            return
        layers.append({'name': name, 'type': 'points', 'xyz': b64(xyz),
                       'color': color, 'size': size, 'visible': visible})
        hud.append((name, color, note, visible))

    def add_mesh(name, verts, tris, color, opacity=1.0, visible=True, note=''):
        layers.append({'name': name, 'type': 'mesh', 'xyz': b64(verts),
                       'idx': b64(tris.astype(np.float32).ravel()),
                       'color': color, 'opacity': opacity, 'visible': visible})
        hud.append((name, color, note, visible))

    # --- the Polycam world ---
    tv, tt = load_obj(os.path.join(args.package, 'scene', 'plush_template_world.obj'))
    add_mesh('plush template', tv, tt, '0xc98a5b', 1.0, True,
             f"spans {height(tv).min():+.0f}..{height(tv).max():+.0f} mm above the plane")
    if args.scan and os.path.exists(args.scan):
        sv, st = load_obj(args.scan)
        add_mesh('registered scan', sv, st, '0x6b7a8f', 1.0, False,
                 'Polycam scan in world coords')
    pq, pt = plane_quad(args.package)
    add_mesh('table_plane.json', pq, pt, '0x3f8fd0', 0.35, True, 'the packaged table plane')

    # --- the cameras' world ---
    board = board_corners_world(args.poke_session, args.package)
    add_points('board corners (camera PnP)', board, '0xff3b30', 0.005, True,
               f"median {np.median(height(board)):+.1f} mm vs plane -- paper ON the real table")

    # --- the pivot recordings ---
    pivot_colors = ['0x34c759', '0xffd60a']
    tip_colors = ['0x00e5ff', '0xff9f0a']
    for i, sess in enumerate(args.pivot):
        tag = os.path.basename(sess.rstrip('/'))
        C, Z, _rms = flap.load_pivot_poses(sess)
        add_points(f'{tag} rig_center', C, pivot_colors[i % 2], 0.0035, True,
                   f"n={len(C)}, median {np.median(height(C)):+.0f} mm")
        tips = C - args.offset_m * Z
        add_points(f'{tag} tip @ {args.offset_m * 1000:.0f}mm', tips,
                   tip_colors[i % 2], 0.0035, True,
                   f"median {np.median(height(tips)):+.1f} mm -- these RESTED on the table")

    # --- the c10 poke session ---
    shipped = load_shipped(args.package)
    if shipped:
        C10 = np.array([t for _R, t in shipped.values()])
        add_points('c10 rig_center (shipped)', C10, '0xaf52de', 0.003, False,
                   f"median {np.median(height(C10)):+.0f} mm")

    rows = []
    for name, color, note, vis in hud:
        chk = 'checked' if vis else ''
        rows.append(f'<label><input type="checkbox" data-l="{name}" {chk}>'
                    f'<span class="s" style="background:#{color[2:]}"></span>'
                    f'<b>{name}</b>{" &mdash; " + note if note else ""}</label>')
    hud_html = ('<div><b>Pivot calibration vs the registered scene</b></div>'
                '<div>drag = rotate, right-drag = pan, scroll = zoom</div>'
                '<div style="margin-top:6px">' + ''.join(rows) + '</div>')

    html = (HTML.replace('__TITLE__', 'pivot calib vs registered scene')
            .replace('__THREE__', open(VENDOR).read())
            .replace('__LAYERS__', json.dumps(layers))
            .replace('__HUD__', hud_html))
    with open(args.output, 'w') as fh:
        fh.write(html)
    print(f"wrote {args.output}  ({os.path.getsize(args.output) / 1e6:.1f} MB)")
    for name, _c, note, _v in hud:
        print(f"  {name:<34} {note}")


if __name__ == '__main__':
    main()
