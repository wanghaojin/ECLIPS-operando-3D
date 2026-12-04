"""Explicit electron-optics simulation (SI Notes S3 and S4).

1. Electrostatic potential of the chamber (pole piece and specimen stage grounded, detector quadrant at 1 V),
   solved on a 201^3 grid by Jacobi iteration.
2. Valid solid angle (VSA) of the detector quadrant: electrons are emitted from the specimen in every direction of a
   phi_num x phi_num grid over the upper hemisphere and traced through the field; the cells whose electrons reach
   the detector form the VSA mask (0/1).
3. Exposure-angle (EA) labels of a height map: for every pixel and every emission direction, a ray is marched over the
   surface; the direction is exposed (1) when the ray leaves the map or rises above its highest point, and occluded
   (0) when it passes below the surface.

Results are cached below --cache_dir (path_tools.py): Cache_Potential/, Cache_ValidSolidAngle/ (VSA mask) and
Cache_Image/ (EA labels, occlusion_{H}x{W}_{P}x{P}.npy, shape (H, W, P, P)).
"""
from __future__ import annotations
import math
import os
import time
from multiprocessing import Pool
from typing import Tuple

import numpy as np
import scipy.interpolate
from numba import jit, prange

import path_tools

cpu_worker_num=15 # number of worker processes
scale=None   # --pixel_size: metres per pixel of the height map
specimen_file=None   # --specimen: height map (.npy, metres)
azimuth_angle_degree= 270
detector_angle_degree=39
electron_energy=5000
phi_num=100
wd=20
specimen_plane_width=14e-3
potential_max_iter=5000
vsa_max_iter=1500   # maximum number of time steps per traced electron (VSA)

class PolePiece:
    # pole piece shaped as a truncated cone
    # radius of the lower bore, m
    r1: float=7.1e-3
    # radius of the upper opening, m
    r2: float=56.5e-3
    # height of the pole piece, m
    real_height: float=71.9e-3
    # height above the specimen stage, mm
    working_distance: float=wd

    # length scale of the SEM grid (grid spacing: distance between two neighbouring cells)
    # SEM-grid spacing, m
    __px_dist: float

    def __init__(self, px_dist: float) -> None:
        self.__px_dist = px_dist

    @property
    def px_dist(self) -> float:
        """Length scale of the SEM grid (grid spacing: distance between two neighbouring cells).

        Returns:
            float: grid spacing, m
        """
        return self.__px_dist

    def get_surface(self) -> np.array:
        """Surface of the pole piece on the SEM grid. The pole piece is grounded, so these cells are held at
        potential 0.

        Returns:
            np.array: (N, 3) grid coordinates of the surface cells
        """
        r1=round(self.r1/self.px_dist)
        r2=round(self.r2/self.px_dist)
        h=round(self.real_height/self.px_dist)

        # The pole piece is axially symmetric, so it is computed per quadrant; here the quadrant x>0, y>0, z>0
        V0=[]
        for hi in range(h+1):
            ri=math.ceil(r1+hi*(r2-r1)/h)
            for x in range(ri+1):
                for y in range(ri+1):
                    if abs((x**2+y**2)**0.5-(r1+hi*(r2-r1)/h))<1:
                        V0.append((x,y,hi))

        # the other three quadrants of the pole-piece surface follow by symmetry
        V1=[]
        for i in V0:
            V1.append(i)
            V1.append((-i[0],i[1],i[2]))
            V1.append((i[0],-i[1],i[2]))
            V1.append((-i[0],-i[1],i[2]))

        # shift into the SEM grid
        V2=[]
        for i in V1:
            V2.append((i[0]+100,i[1]+100,i[2]+100+self.working_distance))
        return np.array(V2)

class Detector:
    # detector: one quadrant (90-degree sector x > 0, |y| < x) of a flat disc below the pole piece
    # radius of the disc, m
    r1: float=9e-3
    # distance of the detector plane below the bottom of the pole piece, m
    real_minus_height: float=2e-3
    # in-plane rotation angle (from rotating the sample)
    azimuth_angle_rad: float # in radians (degree /180*math.pi)
    azimuth_angle_degree: float
    # elevation angle (angle between the detector normal and the horizontal)
    detector_angle_rad: float # in radians (degree /180*math.pi)
    detector_angle_degree: float
    # voltage, V
    voltage: float = 1
    # SEM-grid spacing, m
    px_dist: float =0.001

    def __init__(self, azimuth_angle_degree: float, detector_angle_degree: float):
        """Angles in degrees.

        Args:
            azimuth_angle_degree (float): in-plane rotation angle
            detector_angle_degree (float): elevation angle of the detector
        """
        self.azimuth_angle_degree = azimuth_angle_degree
        self.detector_angle_degree = detector_angle_degree
        # convert to radians
        self.azimuth_angle_rad = azimuth_angle_degree/180*math.pi
        self.detector_angle_rad = detector_angle_degree/180*math.pi

    def get_surface(self):
        """Cells of the detector quadrant on the SEM grid (held at the detector voltage)."""
        r1=round(self.r1/self.px_dist)
        h=round((PolePiece.working_distance*self.px_dist-self.real_minus_height)/self.px_dist)

        V1=[]
        for x in range(1,r1+1):
            for y in range(-r1,r1+1):
                if abs((x**2+y**2)<r1**2)  and (y/x)**2<1 :
                    V1.append((x,y,h))

        # shift into the SEM grid
        V3=[]
        for i in V1:
            V3.append((i[0]+100,i[1]+100,i[2]+100))
        return V3

class SpecimenPlane:
    # the specimen stage is circular (radius, m)
    arm_real_length: float = specimen_plane_width
    # SEM-grid spacing, m
    px_dist: float

    def __init__(self) -> None:
        pass

    def get_surface(self) -> np.array:
        rs=round(self.arm_real_length/self.px_dist)
        # one quadrant first
        V0=[]
        for x in range(rs+1):
            for y in range(rs+1):
                if (x**2+y**2)**0.5<rs:
                    V0.append((x,y,0))
        V1=[]
        for i in V0:
            V1.append(i)
            V1.append((-i[0],i[1],i[2]))
            V1.append((i[0],-i[1],i[2]))
            V1.append((-i[0],-i[1],i[2]))
        # shift to position (100, 100, 100) of the SEM grid
        V2=[]
        for i in V1:
            V2.append((i[0]+100,i[1]+100,i[2]+100))
        return np.array(V2)

@jit(nopython=True, parallel=True)
def update_potential_gs(V, mask, grid_size):
    old_V=V.copy()
    for i in prange(1, grid_size-1):
        for j in range(1, grid_size-1):
            for k in range(1, grid_size-1):
                if mask[i, j, k]:  # mask True: not a boundary cell, so update it
                    V[i, j, k] = (old_V[i+1, j, k] + old_V[i-1, j, k] +
                                  old_V[i, j+1, k] + old_V[i, j-1, k] +
                                  old_V[i, j, k+1] + old_V[i, j, k-1]) * 0.166667
    return V


class SEM:
    px_dist: float = 0.001
    # number of grid cells along each side of the cube; the whole SEM lies in the first octant
    sem_px_size: int = 201
    # real-world size, m
    sem_real_size: float = 0.2
    sem_px_center = np.array([sem_px_size//2, sem_px_size//2, sem_px_size//2])
    sem_real_center = sem_px_center * px_dist

    # pole piece
    pole_piece: PolePiece = PolePiece(px_dist = px_dist)
    # grid coordinates in the SEM space
    pole_piece_pos: Tuple = np.array([100, 100, 100])
    pole_piece_px_surface: np.array

    # detector
    detector: Detector
    detector_px_surface: np.array

    specimen_plane: SpecimenPlane = SpecimenPlane()
    specimen_plane_px_pos = sem_px_center
    specimen_plane_real_pos = specimen_plane_px_pos * px_dist
    specimen_plane_px_surface: np.array

    # electrostatics
    __potential: np.array
    __real_potential = None

    def __init__(self, azimuth_angle_degree: float, detector_angle_degree: float):
        self.detector = Detector(azimuth_angle_degree, detector_angle_degree)
        self.detector.px_dist = self.px_dist
        self.detector_px_surface = self.detector.get_surface()

        self.specimen_plane.px_dist = self.px_dist
        self.specimen_plane_px_surface = self.specimen_plane.get_surface()

        self.pole_piece_px_surface = self.pole_piece.get_surface()

    def __scan_one_px(self, specimen_model_px: np.array, scale: float, phi_num: int, ix: int, iy: int, num_di: int) -> float:
        """EA labels (phi_num, phi_num) of pixel (ix, iy): 1 = the emission direction is exposed."""
        # length and width
        length, width = specimen_model_px.shape

        # emission angles of the electrons (theta and phi use the same discretisation)
        avg_pi = np.pi / phi_num
        thetas = np.arange(phi_num) * avg_pi
        sin_thetas = np.sin(thetas)
        cos_thetas = np.cos(thetas)
        sin_phis = sin_thetas
        cos_phis = cos_thetas

        # precompute the direction vectors
        # x = cos_thetas[i]
        x_matrix = cos_thetas[:, np.newaxis]
        # y = sin_thetas[i] * cos_phis[j]
        y_matrix = sin_thetas[:, np.newaxis] * cos_phis[np.newaxis, :]
        # z = sin_thetas[i] * sin_phis[j]
        z_matrix = sin_thetas[:, np.newaxis] * sin_phis[np.newaxis, :]

        # apply the rotation (rotating the sample)
        cos_azimuth = np.cos(self.detector.azimuth_angle_rad)
        sin_azimuth = np.sin(self.detector.azimuth_angle_rad)
        rotated_x_matrix = x_matrix * cos_azimuth - y_matrix * sin_azimuth
        rotated_y_matrix = x_matrix * sin_azimuth + y_matrix * cos_azimuth
        directions = np.stack((rotated_x_matrix, rotated_y_matrix, z_matrix), axis=-1)

        # every emission direction is tested (the VSA is applied in the forward model)
        omega = np.ones((phi_num, phi_num), dtype=np.uint8)
        valid_omegas = np.argwhere(omega == 1)

        # exposed directions; the indices are the emission angles
        valid_electrons = np.zeros([phi_num,phi_num], dtype=np.uint8)
        max_height = np.max(specimen_model_px)
        for i, j in valid_omegas:
            direction = directions[i, j]

            for di in range(1, num_di):
                displacement =di * direction
                pos_x= round(displacement[0])+ ix
                pos_y= round(displacement[1])+ iy
                if 0<= pos_x< length and 0 <= pos_y< width:
                    pos_z=displacement[2]*scale + specimen_model_px[ix, iy]
                    if pos_z> max_height:
                        valid_electrons[i,j] = 1
                        break
                    if pos_z<specimen_model_px[pos_x,pos_y]:
                        break
                else:
                    valid_electrons[i,j] = 1
                    break
        print("\r Generating Occlusion " + str([ix, iy]), end="")

        return valid_electrons

    def scan_row(self, args):
        specimen_model_px, scale, phi_num, num_di, i = args
        length, width = specimen_model_px.shape
        res_row = np.zeros((width, phi_num, phi_num), dtype=np.uint8)

        for j in range(width):
            valid_electrons = self.__scan_one_px(
                specimen_model_px,
                scale,
                phi_num,
                ix=i,
                iy=j,
                num_di=num_di
            )

            res_row[j, :, :] = valid_electrons

        return i, res_row

    def scan(self, specimen_model_px: np.array, scale: float, phi_num: int) -> np.array:
        """EA labels (H, W, phi_num, phi_num) of a height map in metres; rows run in parallel processes."""
        length, width = specimen_model_px.shape
        num_di = int(2 * (length**2 + width**2)**0.5)
        res = np.zeros((length, width, phi_num, phi_num), dtype=np.uint8)

        args = [(specimen_model_px, scale, phi_num, num_di, i) for i in range(length)]

        with Pool(cpu_worker_num) as pool:
            results = pool.map(self.scan_row, args)

        for i, row in results:
            res[i, :, :, :] = row

        return res

    def get_potential(self, max_iterations: int = 5000, tolerance: float = 1e-4) -> np.array:
        filename = f'potential_{max_iterations}iter_{self.detector.voltage}V_{self.detector.detector_angle_degree}de_{self.pole_piece.working_distance}mmwd.npy'
        filename = os.path.join(path_tools.POTENTIAL_CACHE_PATH, filename)
        if os.path.exists(filename):
            self.__potential = np.load(filename)
            print('Potential Complete')
            return self.__potential

        t0=time.time()
        Vboundary1 = self.pole_piece_px_surface
        Vboundary2 = self.detector_px_surface
        Vboundary3 = self.specimen_plane_px_surface

        # create the potential grid and the mask
        V = np.zeros((self.sem_px_size, self.sem_px_size, self.sem_px_size), dtype=float)
        mask = np.ones_like(V, dtype=bool)

        # set the boundary conditions and update the mask
        indices1 = np.array(Vboundary1)
        indices2 = np.array(Vboundary2)
        indices3 = np.array(Vboundary3)
        mask[indices1[:, 0], indices1[:, 1], indices1[:, 2]] = False
        mask[indices2[:, 0], indices2[:, 1], indices2[:, 2]] = False
        mask[indices3[:, 0], indices3[:, 1], indices3[:, 2]] = False
        # 0 = grounded
        V[indices1[:, 0], indices1[:, 1], indices1[:, 2]] = 0
        V[indices2[:, 0], indices2[:, 1], indices2[:, 2]] = self.detector.voltage
        V[indices3[:, 0], indices3[:, 1], indices3[:, 2]] = 0

        # iterative solution
        for j in range(max_iterations):
            old_V = V.copy()
            V = update_potential_gs(V, mask, self.sem_px_size)
            loss = np.max(np.abs(V - old_V))
            print ("\r Computing Potential"+str([j,loss]), end="")
            if loss < tolerance:
                print(j,tolerance)
                break

        # save the result
        np.save(filename, V)
        self.__potential = V
        print('\n Potential Complete',time.time()-t0)
        return self.__potential

    def get_realworld_potential(self, x: float, y: float, z: float) -> float:
        """Electric potential at real-world coordinates. The origin is at the rear left corner of the SEM (the
        whole SEM lies in the first octant).

        Args:
            x, y, z (float): position, m

        Returns:
            float: potential, V (linear interpolation on the grid)
        """
        if self.__real_potential is None:
            x_1=np.linspace(0, self.sem_real_size, self.sem_px_size)
            y_1=np.linspace(0, self.sem_real_size, self.sem_px_size)
            z_1=np.linspace(0, self.sem_real_size, self.sem_px_size)
            self.__real_potential = np.array([x_1,y_1,z_1])

        result = scipy.interpolate.interpn(self.__real_potential,
                                           self.__potential,
                                           (x,y,z),
                                           method = 'linear')

        return result[0]

    def electric_field(self, x, y, z) -> np.array:
        """Electric field at a real-world position, from the gradient of the potential (forward differences).

        Args:
            x, y, z (float): position, m

        Returns:
            np.array: (Ex, Ey, Ez), V/m
        """
        delta = self.px_dist / 100
        Ex = -(self.get_realworld_potential(x + delta, y, z) - self.get_realworld_potential(x, y, z)) / delta
        Ey = -(self.get_realworld_potential(x, y + delta, z) - self.get_realworld_potential(x, y, z)) / delta
        Ez = -(self.get_realworld_potential(x, y, z + delta) - self.get_realworld_potential(x, y, z)) / delta
        return np.array([Ex, Ey, Ez])

    def valid_solid_angle(self, electron_energy: float, max_iterations: int, phi_num: int, time_step: float = 1e-11) -> np.array:
        """Emission directions from which the electrons finally reach the detector (valid solid angle, VSA).

        Args:
            electron_energy (float): initial electron energy, eV
            max_iterations (int): maximum number of time steps of the simulated electron motion
            phi_num (int): number of equal divisions of each emission angle

        Returns:
            np.array: (phi_num, phi_num) 0/1 mask over (theta, phi)
        """
        filename = f'{electron_energy}ev_{potential_max_iter}iter_{self.detector.voltage}V_{self.detector.detector_angle_degree}de_{self.pole_piece.working_distance}mmwd.npy'
        filename = os.path.join(path_tools.POTENTIAL_VALID_SOLID_ANGLE_PATH, filename)
        if os.path.exists(filename):
            return np.load(filename)

        res = np.zeros((phi_num, phi_num), dtype=int)

        # Charge of an electron in Coulombs (electron_energy in eV)
        ELECTRON_CHARGE = -1.60217662e-19
        # Mass of an electron in kg
        ELECTRON_MASS = 9.10938356e-31

        Energy = - ELECTRON_CHARGE * electron_energy
        # electron speed (the velocity vector is set below)
        speed = (2*Energy/ELECTRON_MASS)**0.5

        avg_pi = math.pi / phi_num
        # spherical coordinates: z is the detector arm at detector_angle_rad = 0
        # loop over the equally spaced theta (spherical theta)
        on_target=0
        for i in range(phi_num):
            # electron emission point (specimen stage position)
            theta_i = avg_pi * i
            # loop over the equally spaced phi (spherical phi)
            for j in range(phi_num):
                position = self.specimen_plane_real_pos.copy()
                # initial conditions
                phi_i = avg_pi * j
                # initial electron velocity vector
                sin_theta_i = math.sin(theta_i)
                cos_theta_i = math.cos(theta_i)
                sin_phi_i = math.sin(phi_i)
                cos_phi_i = math.cos(phi_i)
                velocity = speed * np.array([cos_theta_i, sin_theta_i*cos_phi_i, sin_theta_i*sin_phi_i])
                # trace the electron trajectory
                for it in range(max_iterations):
                    on_target=0
                    # stop when the electron reaches the SEM chamber wall
                    if np.any(abs(position - 0.1) >= 0.09):
                        break

                    x, y, z = position
                    # has the electron reached the detector quadrant?
                    if z > self.sem_real_center[2]+self.pole_piece.working_distance*self.px_dist-self.detector.real_minus_height:
                        if  (x-self.sem_real_center[0])**2+(y-self.sem_real_center[1])**2<self.detector.r1**2 and x-self.sem_real_center[0]>0:
                            if ((y-self.sem_real_center[1])/(x-self.sem_real_center[0]))**2<1:
                                # the electron hit the detector: go to the next angle
                                res[i, j]=1
                                on_target=1
                                break

                    # stop when the electron enters the bore of the pole piece
                    if z > (self.sem_real_center[2] + self.pole_piece.working_distance*self.px_dist) and (x-self.sem_real_center[0])**2+(y-self.sem_real_center[1])**2<self.pole_piece.r1**2 :
                        break

                    # Calculate the force on the electron using F = q * E
                    force = ELECTRON_CHARGE * self.electric_field(x, y, z)

                    # Calculate acceleration using F = m * a
                    acc = force / ELECTRON_MASS
                    # Update velocity and position using the equations of motion
                    velocity += acc * time_step
                    position += velocity * time_step
                print ("\r Computing Solid Angle "+str([i,j])+'  '+str(on_target)+'  '+str(it), end="")

        np.save(filename, res)
        print('\n Solid Angle Complete')
        return res


if __name__ == '__main__':
    import argparse
    _ap = argparse.ArgumentParser(description='Explicit electron-optics simulation: potential, VSA and the '
                                  'per-pixel exposure (occlusion) labels of a height map.')
    _ap.add_argument('--specimen', required=True, help='height map (.npy, metres)')
    _ap.add_argument('--pixel_size', type=float, required=True, help='metres per pixel of the height map')
    _ap.add_argument('--cache_dir', required=True,
                     help='folder for the potential, VSA and occlusion results (Cache_* subfolders)')
    _ap.add_argument('--workers', type=int, default=cpu_worker_num, help='number of worker processes')
    _args = _ap.parse_args()
    specimen_file = _args.specimen
    scale = _args.pixel_size
    cpu_worker_num = _args.workers
    path_tools.set_root(_args.cache_dir)

    sem = SEM(azimuth_angle_degree=azimuth_angle_degree, detector_angle_degree=detector_angle_degree)
    # 1. electrostatic potential (Cache_Potential/)
    sem.get_potential(max_iterations=potential_max_iter)
    # 2. valid solid angle of the detector quadrant (Cache_ValidSolidAngle/{energy}ev_..._mmwd.npy)
    omega = sem.valid_solid_angle(electron_energy, vsa_max_iter, phi_num)
    print(f"VSA: {int(omega.sum())} of {phi_num * phi_num} emission directions reach the detector")

    # 3. EA labels of the height map (Cache_Image/occlusion_{H}x{W}_{P}x{P}.npy)
    specimen = np.load(specimen_file)
    print(specimen.shape)
    sample_space = np.array(specimen, dtype=float)
    occlusion = sem.scan(sample_space, scale, phi_num)
    print(occlusion.shape)

    name = f'occlusion_{sample_space.shape[0]}x{sample_space.shape[1]}_{phi_num}x{phi_num}.npy'
    filename = os.path.join(path_tools.IMAGE_CACHE_PATH, name)

    np.save(filename, occlusion)

    print("Occlusion saved:", filename)
