
"""
Script for making Figure S2 (run make_figure_S2.py).
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import art3d
import LFPy
from lfpykit import CurrentDipoleMoment
from lfpykit.eegmegcalc import NYHeadModel
import ssl
import json
import shutil
import zipfile
import subprocess
from os.path import join
from urllib.request import urlopen

import neuron

np.random.seed(1234)

# The New York head model is needed for the geometry panels B and C of
# Figure S2. If sa_nyhead.mat cannot be found, those panels are skipped and
# the stored lead field below is used instead.
load_headmodel = True

_nyhead_candidates = ["sa_nyhead.mat",
                      os.path.expanduser("~/work/NY_head/sa_nyhead.mat"),
                      "/mnt/work/NY_head/sa_nyhead.mat",
                      os.path.expanduser(
                          "~/work/ElectricBrainSignals/notebooks/Ch-9/sa_nyhead.mat")]
_nyhead_file = next((pth for pth in _nyhead_candidates if os.path.isfile(pth)), None)

nyhead = None

if load_headmodel and _nyhead_file is None:
    print("Could not find sa_nyhead.mat; skipping the head-geometry panels.")   
    load_headmodel = False

if load_headmodel:
    nyhead = NYHeadModel(nyhead_file=_nyhead_file)

    cortex = nyhead.cortex
    elecs = np.array(nyhead.elecs)
    head_tri = np.array(nyhead.head_data["head"]["tri"]).T - 1
    head_vc = np.array(nyhead.head_data["head"]["vc"])
    cortex_tri = np.array(nyhead.head_data["cortex75K"]["tri"]).T - 1
    x_ctx, y_ctx, z_ctx = cortex
    x_h, y_h, z_h = head_vc[0, :], head_vc[1, :], head_vc[2, :]

    # Keep the left-hemisphere electrodes (as before)
    upper_idxs = np.where(elecs[1, :] > 0)[0]
    #elecs = elecs[:, upper_idxs]
    num_elecs = elecs.shape[1]

    eeg_elec_idx = 222
    vertex_idx = np.argmax(np.abs(nyhead.lead_field_normal[:, eeg_elec_idx]))

    # Closest electrode to the source
    eeg_elec_idx = np.argmin(np.sqrt(np.sum((cortex[:, vertex_idx, None] -
                                             elecs[:3, :]) ** 2, axis=0)))

    print(eeg_elec_idx)

    dipole_loc = cortex[:, vertex_idx]            # snap to nearest cortex vertex
    print("MTG source vertex:", np.round(dipole_loc, 1), "mm")
    nyhead.set_dipole_pos(dipole_loc)
    print("Vertex normal direction:", np.round(nyhead.cortex_normal_vec, 3))

    print("Closest EEG electrode location:", elecs[:, eeg_elec_idx], eeg_elec_idx)

    print("Max lead field: ", np.max(np.abs(nyhead.lead_field)))

    tES_field = nyhead.lead_field_normal[vertex_idx, eeg_elec_idx]

    print("tES lead field (V/m): ",  tES_field)

    # Rotation mapping the cell's z-axis onto the cortical surface normal,
    # decomposed into the Euler angles used by LFPy's set_rotation(..., 'xyz').
    _R_surf = nyhead.rotate_dipole_to_surface_normal(np.eye(3))
    surface_rotation = [np.arctan2(_R_surf[2, 1], _R_surf[2, 2]),
                        np.arcsin(-np.clip(_R_surf[2, 0], -1, 1)),
                        np.arctan2(_R_surf[1, 0], _R_surf[0, 0])]
else:
    tES_field = 0.44291753583824356

dt = 2**-4
tstop = 1000
cutoff = 1000

n_tsteps_ = int((tstop + cutoff) / dt ) + 1
tvec = np.arange(n_tsteps_) * dt

stim_freqs = np.fft.fftfreq(int(tstop / dt), dt / 1000)

pidxs = stim_freqs > 0.0
stim_freqs = stim_freqs[pidxs]

stim_current = np.zeros(len(tvec))

for freq in stim_freqs:
    stim_current += np.sin(2 * np.pi * freq * tvec / 1000. + np.random.uniform(0, 2 * np.pi))

input_idx = 0

make_passive = True

# Human pyramidal (middle temporal gyrus), perisomatic.

model_id = 626170736

cell_name = f"allen_{model_id}"

allen_folder = "allen_cell_models"           # .../brainsignals/cell_models/allen
os.makedirs(allen_folder, exist_ok=True)
_loaded_mod_folders = set()

def align_cell_to_axes(cell):
    """
    Based on code from: https://github.com/lastis/LFPy_util/
    Rotates the cell such that **y_axis** is paralell to the global y-axis and
    **x_axis** will be aligned to the global x-axis as well as possible.
    **y_axis** and **x_axis** should be orthogonal, but need not be.
    :param `~LFPy.Cell` cell:
        Initialized Cell object to rotate.

    """

    from sklearn.decomposition import PCA
    points = np.array([cell.x.mean(axis=1),
                       cell.y.mean(axis=1),
                       cell.z.mean(axis=1)])
    pca = PCA(n_components=3)
    pca.fit(points[:3].T)
    axes = pca.components_

    y_axis = np.asarray(axes[2])
    y_axis = y_axis / np.linalg.norm(y_axis)

    dx = y_axis[0]
    dy = y_axis[1]
    dz = y_axis[2]

    x_angle = -np.arctan2(dz, dy)
    z_angle = np.arctan2(dx, np.sqrt(dy * dy + dz * dz))

    cell.set_rotation(x_angle, None, z_angle)
    x_axis = axes[1]
    if x_axis is None:
        return

    x_axis = np.asarray(x_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)

    Rx = rotation_matrix([1, 0, 0], x_angle)
    Rz = rotation_matrix([0, 0, 1], z_angle)

    x_axis = np.dot(x_axis, Rx)
    x_axis = np.dot(x_axis, Rz)

    dx = x_axis[0]
    dz = x_axis[2]

    y_angle = np.arctan2(dz, dx)
    cell.set_rotation(None, y_angle, None)

    if np.abs(np.min(cell.z)) > np.abs(np.max(cell.z)):
        cell.set_rotation(x=np.pi)


def rotation_matrix(axis, theta):
    """
    Based on code from: https://github.com/lastis/LFPy_util/
    Return the rotation matrix associated with counterclockwise rotation about
    the given axis by theta radians.
    Uses the Euler-rodrigues formula
    """
    theta = -theta
    axis = np.asarray(axis)
    theta = np.asarray(theta)
    axis = axis / np.sqrt(np.dot(axis, axis))
    a = np.cos(theta / 2)
    b, c, d = -axis * np.sin(theta / 2)
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
    return np.array([[aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
                     [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
                     [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]])

def _nrnivmodl_bin():
    """Locate nrnivmodl. Prefer the console-script wrapper next to the running
    python; the copy under neuron/.data/bin has a build path baked in and fails."""
    cand = join(os.path.dirname(sys.executable), "nrnivmodl")
    if os.path.isfile(cand):
        return cand
    exe = shutil.which("nrnivmodl")
    if exe and os.path.isfile(exe):
        return exe
    raise RuntimeError("nrnivmodl not found")


def download_allen_model(model_id):
    """Download and unzip an Allen neuronal model into allen_folder."""
    model_id = str(model_id)
    zip_path = join(allen_folder, f"neuronal_model_{model_id}.zip")
    out_dir = join(allen_folder, f"neuronal_model_{model_id}")
    url = f"https://api.brain-map.org/neuronal_model/download/{model_id}"
    print("Downloading Allen model", model_id, "from", url)
    u = urlopen(url, context=ssl._create_unverified_context())
    with open(zip_path, "wb") as f:
        f.write(u.read())
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    os.remove(zip_path)
    return out_dir


def return_allen_cell_model(model_id, dt, tstop, cutoff, make_passive=False):
    """Build an LFPy.Cell from an Allen Cell Types biophysical model.
    Tested previously against the AllenSDK/BMTK versions of the same models."""
    model_id = str(model_id)
    model_folder = join(allen_folder, f"neuronal_model_{model_id}")
    if not os.path.isdir(model_folder):
        download_allen_model(model_id)

    mod_folder = join(model_folder, "modfiles")
    if not os.path.isdir(join(mod_folder, "x86_64")):
        print("Compiling mechanisms ...")
        cwd = os.getcwd()
        os.chdir(mod_folder)
        try:
            subprocess.run([_nrnivmodl_bin()], check=True)
        finally:
            os.chdir(cwd)

    if mod_folder not in _loaded_mod_folders:
        neuron.load_mechanisms(mod_folder)
        _loaded_mod_folders.add(mod_folder)

    params = json.load(open(join(model_folder, "fit_parameters.json")))
    manifest = json.load(open(join(model_folder, "manifest.json")))
    metadata = json.load(open(join(model_folder, "model_metadata.json")))
    morph_file = join(model_folder, "reconstruction.swc")
    model_type = manifest["biophys"][0]["model_type"]

    Ra = params["passive"][0]["ra"]
    if model_type == "Biophysical - perisomatic":
        e_pas = params["passive"][0]["e_pas"]
        cms = params["passive"][0]["cm"]

    neuron.h.celsius = params["conditions"][0]["celsius"]
    reversal_potentials = params["conditions"][0]["erev"]
    active_mechs = params["genome"]

    cell_parameters = {
        'morphology': morph_file,
        'v_init': -85,
        'passive': False,
        'nsegs_method': 'fixed_length',
        'max_nsegs_length': 10.,
        'dt': dt,
        'tstart': 0,          # let the cell settle; recorders start at t=0
        'tstop': tstop + cutoff,
        'pt3d': True,
        'extracellular': True,   # needed for imem
        'custom_code': [join(allen_folder, 'remove_axon.hoc')],
    }
    cell = LFPy.Cell(**cell_parameters)
    cell.metadata = metadata
    cell.manifest = manifest

    if make_passive and model_type != "Biophysical - perisomatic":
        raise RuntimeError("make_passive only implemented for perisomatic models")

    for sec in neuron.h.allsec():
        sec.insert("pas")
        sectype = sec.name().split("[")[0]
        if model_type == "Biophysical - perisomatic":
            sec.e_pas = e_pas
            for cm_dict in cms:
                if cm_dict["section"] == sectype:
                    exec("sec.cm = {}".format(cm_dict["cm"]))
        sec.Ra = Ra

        for sec_dict in active_mechs:
            if sec_dict["section"] == sectype:

                if sec_dict["mechanism"] == "":
                    # This is the passive mechanism
                    if sec_dict["name"] != "g_pas":
                        raise RuntimeError("Something wrong with model building function!")
                    exec("sec.{} = {}".format(sec_dict["name"], sec_dict["value"]))
                else:
                    if not make_passive:
                        if not sec.has_membrane(sec_dict["mechanism"]):
                            sec.insert(sec_dict["mechanism"])
                        exec("sec.{} = {}".format(sec_dict["name"], sec_dict["value"]))
        if not make_passive:
            for sec_dict in reversal_potentials:
                if sec_dict["section"] == sectype:
                    for key in sec_dict.keys():
                        if not key == "section":
                            exec("sec.{} = {}".format(key, sec_dict[key]))

    neuron.h.secondorder = 0
    align_cell_to_axes(cell)
    return cell


def return_cell_model(tstop, dt, cutoff, make_passive, cell_name, rotation=None):
    neuron.h("forall delete_section()")

    if "allen" in cell_name:
        cell_id = cell_name.split("_")[1]
        cell = return_allen_cell_model(cell_id, dt, tstop, cutoff,
                                       make_passive=make_passive)

    else:
        raise ValueError(f"Did not recognize cell name: {cell_name}")
    if rotation is not None:
        cell.set_rotation(x=rotation[0], y=rotation[1], z=rotation[2], rotation_order='xyz')

    return cell


def make_sinusoidal_current_stimuli(cell, input_idx, freqs,
                                    tvec, input_scaling=0.001):

    I = np.zeros(len(tvec))
    for freq in freqs:
        I += np.cos(2 * np.pi * freq * tvec/1000.)
    input_array = input_scaling * I
    noise_vec = neuron.h.Vector(input_array)

    i = 0
    syn = None
    for sec in cell.allseclist:
        for seg in sec:
            if i == input_idx:
                print("Input inserted in ", sec.name())
                syn = neuron.h.ISyn(seg.x, sec=sec)
            i += 1
    if syn is None:
        raise RuntimeError("Wrong stimuli index")
    syn.dur = 1E9
    syn.delay = 0
    noise_vec.play(syn._ref_amp, cell.dt)
    return cell, syn, noise_vec


def return_freq_and_amplitude(tvec, sig):
    """ Returns the amplitude and frequency of the input signal"""
    import scipy.fftpack as ff
    sig = np.array(sig)
    if len(sig.shape) == 1:
        sig = np.array([sig])
    elif len(sig.shape) == 2:
        pass
    else:
        raise RuntimeError("Not compatible with given array shape!")
    timestep = (tvec[1] - tvec[0])/1000. if type(tvec) in [list, np.ndarray] else tvec
    sample_freq = ff.fftfreq(sig.shape[1], d=timestep)
    pidxs = np.where(sample_freq > 0)
    freqs = sample_freq[pidxs]

    Y = ff.fft(sig, axis=1)[:, pidxs[0]]

    amplitude = np.abs(Y)/Y.shape[1]
    return freqs, amplitude


def mark_subplots(axes, letters='ABCDEFGHIJKLMNOPQRSTUVWXYZ',
                  xpos=-0.12, ypos=1.15):

    if not type(axes) is list:
        axes = [axes]

    for idx, ax in enumerate(axes):
        ax.text(xpos, ypos, letters[idx].capitalize(),
                horizontalalignment='center',
                verticalalignment='center',
                fontweight='bold',
                fontsize=10,
                transform=ax.transAxes)


def simplify_axes(axes):

    if not type(axes) is list:
        axes = [axes]

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.get_xaxis().tick_bottom()
        ax.get_yaxis().tick_left()


def _euler_xyz_matrix(rotation):
    """Rotation matrix equivalent to LFPy's set_rotation(x, y, z, 'xyz'),
    which applies Rz(z) Ry(y) Rx(x) to the geometry."""
    rx, ry, rz = rotation
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz), np.cos(rz), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx


def _rotation_matrix(d):
    """Rotation matrix bringing the z-axis onto the direction given by the
    cross product `d`. Used to orient the flat EEG-electrode discs."""
    sin_angle = np.linalg.norm(d)
    if sin_angle == 0:
        return np.identity(3)
    d = d / sin_angle
    eye = np.eye(3)
    ddt = np.outer(d, d)
    skew = np.array([[0, d[2], -d[1]],
                     [-d[2], 0, d[0]],
                     [d[1], -d[0], 0]], dtype=np.float64)
    return ddt + np.sqrt(1 - sin_angle**2) * (eye - ddt) + sin_angle * skew


def _pathpatch_2d_to_3d(pathpatch, z=0, normal='z'):
    """Turn a 2D matplotlib patch into a 3D patch lying in the plane with the
    given normal vector."""
    if type(normal) is str:
        index = "xyz".index(normal)
        normal = np.roll((1.0, 0, 0), index)
    normal = normal / np.linalg.norm(normal)
    path = pathpatch.get_path()
    trans = pathpatch.get_patch_transform()
    path = trans.transform_path(path)
    pathpatch.__class__ = art3d.PathPatch3D
    pathpatch._code3d = path.codes
    pathpatch._facecolor3d = pathpatch.get_facecolor
    verts = path.vertices
    M = _rotation_matrix(np.cross(normal, (0, 0, 1)))
    pathpatch._segment3d = np.array([np.dot(M, (x, y, 0)) + (0, 0, z)
                                     for x, y in verts])
    pathpatch._axlim_clip = False  # required by matplotlib >=3.10 Axes3D.draw


def _pathpatch_translate(pathpatch, delta):
    pathpatch._segment3d += delta


def _elec_oval(pos, normal, r=6., npts=60):
    """Outline of a flat, circular electrode of radius `r` (mm) centred at
    `pos` with the given surface normal, as a 3 x npts array."""
    n = normal / np.linalg.norm(normal)
    ref = np.array([0, 0, 1.]) if abs(n[2]) < 0.9 else np.array([0, 1., 0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    th = np.linspace(0, 2 * np.pi, npts)
    return pos[:, None] + r * np.cos(th) * u[:, None] + r * np.sin(th) * v[:, None]


def plot_head_geometry(ax_head, ax_geom, cell):
    """Draw the location of the modelled cell in the New York head model.

    `ax_head` (a 3D axes) gets the cortical and head surfaces seen from the
    left, with all left-hemisphere EEG electrodes as grey discs, the
    electrode closest to the cell in orange and the cell location as a black
    dot. `ax_geom` gets a cross-section of the cortical surface in the x-z
    plane through that location, with the morphology of `cell` drawn to scale
    (note that the cell is ~0.5 mm tall on a ~40 mm wide axis) and the
    projected outline of the closest electrode in orange.

    Adapted from the notebook used for the active-cell control simulations.
    """
    ax_head.plot_trisurf(x_ctx, y_ctx, z_ctx, triangles=cortex_tri,
                         color="pink", zorder=0)
    ax_head.plot_trisurf(x_h, y_h, z_h, triangles=head_tri, color="#c87137",
                         zorder=0, alpha=0.15)
    for elec_idx in np.where(elecs[0, :] < 0)[0]:
        fc = 'orange' if elec_idx == eeg_elec_idx else 'gray'
        disc = Circle((0, 0), 4, facecolor=fc, zorder=-elecs[0, elec_idx],
                      edgecolor='k', lw=0.0)
        ax_head.add_patch(disc)
        _pathpatch_2d_to_3d(disc, z=0, normal=elecs[3:, elec_idx])
        _pathpatch_translate(disc, elecs[:3, elec_idx])
    # Push the source marker toward the viewer so it is not hidden in the cortex
    marker = dipole_loc.copy()
    marker[0] -= 18
    ax_head.plot([marker[0]], [marker[1]], [marker[2]], 'o', c='k', ms=3,
                 zorder=1e4)
    ax_head.view_init(elev=0, azim=0)
    ax_head.axis('off')

    # Cortical surface in the x-z plane through the source location
    xz_plane_idxs = np.where(np.abs(cortex[1, :] - dipole_loc[1]) < 1.5)[0]
    ax_geom.scatter(cortex[0, xz_plane_idxs], cortex[2, xz_plane_idxs],
                    s=6, c='pink')

    start = np.array([cell.x[:, 0], cell.y[:, 0], cell.z[:, 0]])
    end = np.array([cell.x[:, -1], cell.y[:, -1], cell.z[:, -1]])
    # Translated (and converted from µm to mm) so that the outermost point
    # along the surface normal sits at the cortical vertex.
    seg_centers = 0.5 * (start + end)

    ax_geom.plot(cell.x / 1000
                 + dipole_loc[0],
                 (cell.z / 1000
                  + dipole_loc[2]), c='k', lw=0.5, zorder=1)

    oval = _elec_oval(elecs[:3, eeg_elec_idx], elecs[3:, eeg_elec_idx], r=6.)
    ax_geom.fill(oval[0], oval[2], facecolor='orange', edgecolor='k', lw=0,
                 alpha=0.85, zorder=4)

    ax_geom.plot([dipole_loc[0] - 10, dipole_loc[0] - 10],
                 [dipole_loc[2] - 15, dipole_loc[2] - 5], c='k', lw=1)
    ax_geom.text(dipole_loc[0] - 9, dipole_loc[2] - 10, "10 mm", ha='left',
                 va="center", fontsize=7)


def run_RT_based_simulation(cell_name, dt, tstop, cutoff, input_idx,
                            tES_current, lead_field):

    scale_factor = 1e0
    cell = return_cell_model(cell_name=cell_name, dt=dt, tstop=tstop,
                             cutoff=cutoff, make_passive=True)

    noise_vec = neuron.h.Vector(tES_current * scale_factor)

    i = 0
    syn = None
    for sec in cell.allseclist:
        for seg in sec:
            if i == input_idx:
                print("Input inserted in ", sec.name())
                syn = neuron.h.ISyn(seg.x, sec=sec)
            i += 1
    if syn is None:
        raise RuntimeError("Wrong stimuli index")
    syn.dur = 1E9
    syn.delay = 0
    noise_vec.play(syn._ref_amp, cell.dt)

    cell.simulate(rec_vmem=True, rec_imem=True)

    keep_idxs = cell.tvec > cutoff
    cell.imem = cell.imem[:, keep_idxs]
    cell.vmem = cell.vmem[:, keep_idxs]
    cell.somav = cell.somav[keep_idxs]
    noise_vec = np.array(noise_vec)[keep_idxs]
    cell.tvec = cell.tvec[keep_idxs]
    cell.tvec -= cell.tvec[0]

    p = CurrentDipoleMoment(cell).get_transformation_matrix() @ cell.imem
    #p = p[2, :]

    eeg = lead_field * p[2, :] * 1E-9

    # 1 nA / Hz intracellular stim to 5 mA / Hz TES. Gives Vm response to TES in mV / Hz
    vm_response_RT = eeg * 5e6

    # EEG to nV
    eeg *= 1e6

    print("p: ", p)
    print("EEG: ", eeg)
    print(np.std(p))
    print(lead_field)

    #eeg -= np.mean(eeg)

    xf = np.fft.fftfreq(len(cell.tvec), cell.dt / 1000)
    pidxs = xf > 0.0
    xf = xf[pidxs]

    print(f"Extracted freqs: {xf}")
    print(f"Expected  freqs: {stim_freqs}")

    freqs, yf1 = return_freq_and_amplitude(cell.tvec, noise_vec)
    freqs, yf2 = return_freq_and_amplitude(cell.tvec, p)
    freqs, yf3 = return_freq_and_amplitude(cell.tvec, eeg)
    freqs, vm_response_RT_PSD = return_freq_and_amplitude(cell.tvec, vm_response_RT)

    np.save(join("results", "human_PC_1mA_TES_response.npy"), [freqs, vm_response_RT_PSD[0]])

    fig = plt.figure(figsize=(14, 5))
    fig.subplots_adjust(wspace=0.6, right=0.98, top=0.90, hspace=0.4, left=0.35, bottom=0.1)

    # Left-hand column: the morphology, and (if the head model is available)
    # the location of the cell in the New York head model.
    ax_neur = fig.add_axes([0.005, 0.04, 0.10, 0.90], aspect=1, frameon=False,
                           xticks=[], yticks=[])

    ax_head = ax_geom = None
    if load_headmodel:
        ax_head = fig.add_axes([0.10, 0.56, 0.21, 0.44], projection='3d',
                               facecolor="none", computed_zorder=False,
                               rasterized=True)
        ax_head.set(xlim=[-80, 80], ylim=[-70, 70], zlim=[-70, 70],
                    xticks=[], yticks=[], zticks=[])
        ax_geom = fig.add_axes([0.13, 0.03, 0.17, 0.42], aspect=1,
                               frameon=False, xticks=[], yticks=[],
                               xlim=[dipole_loc[0] - 20, dipole_loc[0] + 20],
                               ylim=[dipole_loc[2] - 20, dipole_loc[2] + 25])

    ax1 = fig.add_subplot(241, xlabel="time (ms)", ylabel="nA", title="input current")
    ax1_psd = fig.add_subplot(245, xlabel="frequency (Hz)", ylabel="nA/Hz",
                              ylim=[np.median(yf1) / 10, np.median(yf1) * 10])

    ax2 = fig.add_subplot(242, xlabel="time (ms)", ylabel="nAµm", title="current dipole moment")
    ax2_psd = fig.add_subplot(246, xlabel="frequency (Hz)", ylabel="nAµm/Hz")

    ax3 = fig.add_subplot(243, xlabel="time (ms)", ylabel="nV", title="EEG")
    ax3_psd = fig.add_subplot(247, xlabel="frequency (Hz)", ylabel="nV/Hz")

    ax4_psd = fig.add_subplot(248, xlabel="frequency (Hz)", ylabel=r"mV/Hz",
                              title=r"$V_{\rm m}$ responses")

    ax_neur.plot(cell.x.T, cell.z.T, c='k', lw=0.5, zorder=1)
    ax_neur.plot(cell.x[0].mean(), cell.z[0].mean(), 'ok', ms=5)

    ax1.plot(cell.tvec, noise_vec, c='k')
    ax2.plot(cell.tvec, p[2, :], label="$P_z$")
    ax2.plot(cell.tvec, p[1, :], label="$P_y$")
    ax2.plot(cell.tvec, p[0, :], label="$P_x$")

    ax3.plot(cell.tvec, eeg, c='k')

    ax1_psd.loglog(freqs, yf1[0], c='k')
    ax2_psd.loglog(freqs, yf2[0], label="$P_x$")
    ax2_psd.loglog(freqs, yf2[1], label="$P_y$")
    ax2_psd.loglog(freqs, yf2[2], label="$P_z$")
    ax3_psd.loglog(freqs, yf3[0] * 1e3, c='k')

    if load_headmodel:
        # To get the correct rotation of the cell in cortex, we make a new cell model
        del cell
        R_surf = nyhead.rotate_dipole_to_surface_normal(np.eye(3))
        rot_x = np.arctan2(R_surf[2, 1], R_surf[2, 2])
        rot_y = np.arcsin(-np.clip(R_surf[2, 0], -1, 1))
        rot_z = np.arctan2(R_surf[1, 0], R_surf[0, 0])
        cortex_rotation = [rot_x, rot_y, rot_z]
        cell = return_cell_model(cell_name=cell_name, dt=dt, tstop=tstop,
                                 cutoff=cutoff, make_passive=True,
                                 rotation=cortex_rotation)
        plot_head_geometry(ax_head, ax_geom, cell)

    dVm_pn = point_neuron_stim_response(freqs)
    l1, = ax4_psd.loglog(freqs, vm_response_RT_PSD[0], 'k')
    l2, = ax4_psd.loglog(freqs, dVm_pn / dVm_pn[0] * np.max(vm_response_RT_PSD) , c='r')

    ax4_psd.legend([l1, l2], ["TES to human\nPC model",
                              "current input\nto point neuron"],
                   frameon=False, ncol=1, loc=(0., 1.3))

    ax2_psd.legend(frameon=False, ncol=1, loc="upper right")
    # ax2.legend(frameon=False, ncol=1, loc="upper right")

    # Panel letters: A morphology, B head model, C cortical cross-section,
    # then the time courses and spectra as before.
    flat_axes = [ax for ax in fig.axes if ax is not ax_head]
    letters = "ABCDEFGHIJ" if load_headmodel else "ABCDEFGHI"
    mark_subplots(flat_axes, letters.replace("B", "", 1) if load_headmodel
                  else letters)
    mark_subplots(ax_neur, "A", ypos=1, xpos=0.1)
    if load_headmodel:
        ax_head.text2D(0.1, 0.95, "B", fontweight="bold", fontsize=10,
                       ha="center", va="center", transform=ax_head.transAxes)
    simplify_axes(flat_axes)
    os.makedirs("figures", exist_ok=True)
    #fig.savefig(join("figures", f"control_RT_sim_{cell_name}.png"))
    fig.savefig(join("figures", f"control_RT_sim_{cell_name}.pdf"))
    plt.close(fig)

    plt.show()

    return eeg

def point_neuron_stim_response(f, tau_m=10., C_m=100.):
    """
    The neuron's subthreshold RC response gives
        |dVm| = I_amp * R / sqrt(1 + (2*pi*f*tau_m)^2),
    with membrane resistance R = tau_m / C_m (matching NEST's tau_m = R*C_m).
    """
    tau_si = tau_m * 1e-3            # ms -> s
    C_si = C_m * 1e-12              # pF -> F
    R_si = tau_si / C_si            # Ohm; R = tau_m / C_m
    I_si = 1e-9  # nA -> A
    dVm = I_si * R_si / np.sqrt(1 + (2*np.pi*f*tau_si)**2)
    return dVm

if __name__ == "__main__":
    # Figure S2 is made by make_figure_S2.py, which calls this same function.
    eeg = run_RT_based_simulation(cell_name, dt, tstop, cutoff, input_idx,
                                  stim_current, tES_field)
