"""Where the printed AprilTag actually sits on the mount's pad.

`cad_geometry.py` reads the 3D-printed part and reports the **pad** centre:
radius 19.350 mm, axial height 8.161 mm, tilt 45 deg. For three sessions
`rig_geometry.py` placed the tag centre there. But the tag is a printed sheet
glued onto the pad, and it is not in the CAD -- so where it lands depends on how
it was glued, which the STL cannot tell us.

Operator account (2026-10-26): 18 mm black squares printed centred on **30 mm**
sheets, each glued to the ~**25.2 mm** pad by aligning their **upper-left
corners**. The tag centre therefore sits 15 mm from that corner in both in-plane
directions, while the pad centre sits at 12.6 mm. The tag centre is displaced
**in the plane of the pad** by 2.4 mm down-slope and 2.4 mm tangentially.

Two consequences, both of which bit:

1. The down-slope component moves the tag centre **outward and downward** along
   the 45 deg pad -- outward by 2.4*cos45 = 1.70 mm (radius 19.350 -> 21.118 mm
   in-plane) and downward by the same 1.70 mm (axial 8.161 -> 6.393 mm). The
   outward part made the rig model ~9 % too small, so PnP solved it too close and
   the whole reconstructed world came out 5-7 % short. The downward part shortened
   the real lever arm by 1.77 mm relative to the coded chain.

2. The tangential component **cannot be represented by any radius**. Translating
   a tag within its own plane does not rotate it, so the tag's position azimuth
   shifts by atan(2.4/21.118) = 6.5 deg while its normal's azimuth does not.
   Fitting an effective radius (21.254 = hypot(21.118, 2.4)) gets the distance
   from the axis right and the azimuth wrong.

Everything here is derived from measured dimensions with no free parameter.
"""
import numpy as np

# Operator-measured, 2026-10-26.
SHEET_SIDE_M = 0.030     # printed marker sheet, 18 mm black square centred on it
PAD_SIDE_M = 0.0252      # 3D-printed pad (CAD nominal 25.000 mm)
TAG_SIDE_M = 0.018       # black square edge, calipered twice


def pad_top_edge_from_cad(pad_radius_m, pad_axial_m, tilt_deg, pad_side_m=PAD_SIDE_M):
    """(radius, axial) of the pad's upper edge -- the corner used as the glue datum.

    The pad's in-plane 'up-slope' direction is (-sin tilt, +cos tilt) in
    (radial, axial), so its upper edge lies half a pad-side along that from the
    pad centre. For the CAD pad this lands at axial 17.0 mm, the mount's top
    face, which is what makes the corner findable by eye when gluing.
    """
    theta = np.radians(tilt_deg)
    half = pad_side_m / 2.0
    return (pad_radius_m - half * np.sin(theta),
            pad_axial_m + half * np.cos(theta))


def tag_centre_from_marker_placement(pad_radius_m, pad_axial_m, tilt_deg,
                                     sheet_side_m=SHEET_SIDE_M,
                                     pad_side_m=PAD_SIDE_M):
    """(in-plane radius, tangential offset, axial height) of the printed tag centre.

    Upper-left corners aligned, so the tag centre is sheet_side/2 from that corner
    along both in-plane axes, against pad_side/2 for the pad centre.
    """
    theta = np.radians(tilt_deg)
    r_top, z_top = pad_top_edge_from_cad(pad_radius_m, pad_axial_m, tilt_deg, pad_side_m)
    down_slope = sheet_side_m / 2.0          # from the top edge, along the pad
    tangential = (sheet_side_m - pad_side_m) / 2.0
    return (r_top + down_slope * np.sin(theta),
            tangential,
            z_top - down_slope * np.cos(theta))


def effective_radius_m(pad_radius_m, pad_axial_m, tilt_deg, **kw):
    """Distance from the tube axis to the tag centre -- what a radius-only model
    can at best reproduce. Keeps the magnitude, loses the 6.5 deg azimuth shift.
    """
    r, v, _z = tag_centre_from_marker_placement(pad_radius_m, pad_axial_m, tilt_deg, **kw)
    return float(np.hypot(r, v))


def lever_arm_m(pad_radius_m, pad_axial_m, tilt_deg, ring_gap_m=0.120,
                cap_ring_to_broad_face_m=0.011, broad_face_to_contact_m=0.0047, **kw):
    """rig_center -> tactile contact, with rig_center at the tag-centre plane.

    Same ring-gap chain as config/current_geometry.json, but with the tag centre's
    true axial height in place of the pad's.
    """
    _r, _v, z = tag_centre_from_marker_placement(pad_radius_m, pad_axial_m, tilt_deg, **kw)
    return float(z + ring_gap_m + cap_ring_to_broad_face_m + broad_face_to_contact_m)


if __name__ == '__main__':
    PAD_R, PAD_Z, TILT = 0.019350, 0.008161, 45.0
    r, v, z = tag_centre_from_marker_placement(PAD_R, PAD_Z, TILT)
    print(f'CAD pad centre      : radius {PAD_R*1000:7.3f} mm   axial {PAD_Z*1000:7.3f} mm')
    print(f'pad upper edge      : radius {pad_top_edge_from_cad(PAD_R,PAD_Z,TILT)[0]*1000:7.3f} mm'
          f'   axial {pad_top_edge_from_cad(PAD_R,PAD_Z,TILT)[1]*1000:7.3f} mm')
    print(f'printed tag centre  : radius {r*1000:7.3f} mm   axial {z*1000:7.3f} mm'
          f'   tangential {v*1000:6.3f} mm')
    print(f'effective radius    : {effective_radius_m(PAD_R,PAD_Z,TILT)*1000:7.3f} mm'
          f'   (board calibration 21.21, operator caliper 21.19)')
    print(f'tag centre-to-centre: {effective_radius_m(PAD_R,PAD_Z,TILT)*np.sqrt(3)*1000:7.3f} mm'
          f'   (operator caliper 36.7)')
    print(f'lever arm           : {lever_arm_m(PAD_R,PAD_Z,TILT)*1000:7.3f} mm'
          f'   (c10 contact onset 142.2)')
