# Prelims
import numpy as np
import scipy
import matplotlib.pyplot as plt
import dedalus.public as d3
import logging
logger = logging.getLogger(__name__)
dtype = np.float64

# Parameters
NLc = 10
Lx, Lz = 2*np.pi, 1 # Julien and Knobloch 2007 JMP find Lcrit to be ~4.5, so we need Lx and Ly to be quite big
# Lx, Lz = NLc*4.8154, 1 
Nx, Nz = 64, 32 # 512, 512, 64
dealias = 3/2
# stop_sim_time = 0.5
timestepper = d3.RK443
max_timestep = 5e-4
dtype = np.float64
sigma = 1 # Prandtl Number

# Fields
coords = d3.CartesianCoordinates('x', 'z')
dist = d3.Distributor(coords, dtype=dtype)
xbasis = d3.RealFourier(coords['x'], Nx, bounds=(0, Lx), dealias=3/2)
zbasis = d3.Chebyshev(coords['z'], Nz, bounds=(0, Lz), dealias=3/2)
z_grid = dist.Field(name='z_grid', bases=zbasis)
z = dist.local_grid(zbasis)
z_grid['g'] = z
x, z = dist.local_grids(xbasis, zbasis)
ex, ez = coords.unit_vector_fields(dist)

theta_bar = dist.Field(name='theta_bar', bases=(zbasis))
theta_prime = dist.Field(name='theta_prime', bases=(xbasis, zbasis)) # need theta' to depend on x,y,z
psi = dist.Field(name='psi', bases=(xbasis, zbasis))
w = dist.Field(name='w', bases=(xbasis, zbasis))
mu = dist.Field(name='mu', bases=(zbasis)) # Latent heating

lift_basis = zbasis.derivative_basis(1)
lift = lambda A, n: d3.Lift(A, lift_basis, n)
tau_theta_bar = dist.Field(name='tau_theta_bar') # only depends on Z
tau_theta_bar_2 = dist.Field(name='tau_theta_bar_2') # only depends on Z
tau_psi = dist.Field(name='tau_psi', bases=(xbasis))
tau_psi_gauge = dist.Field(name='tau_psi_gauge')
tau_w = dist.Field(name='tau_w', bases=(xbasis))

# Problem
problem = d3.IVP([theta_bar, theta_prime, psi, w, tau_theta_bar, tau_theta_bar_2, tau_psi, tau_psi_gauge, tau_w], namespace=locals())

### Some useful substitutions
horizontal_mean = lambda A : d3.Integrate(A, ('x'))/(Lx)
vertical_integral = lambda A : d3.Integrate(A, ('z'))
volume_integral = lambda A : d3.Integrate(A, ('x', 'z'))
volume_mean = lambda A : d3.Integrate(A, ('x', 'z'))/(Lx*Lz)
dx = lambda A: d3.Differentiate(A, coords['x'])
dz = lambda A: d3.Differentiate(A, coords['z'])
laplacian_horizontal = lambda A : dx(dx(A))
laplacian2_horizontal = lambda A : dx(dx(dx(dx(A))))
u = w*ez # define the velocity here for CFL

# Heaviside substitution
k = 1e10
H = lambda A: 0.5*(1 + np.tanh(k*A))

mu.change_scales(3/2)
z_grid.change_scales(3/2)
mu['g'] += 4000 # mu_tilde in new reduced equations

### Main equations
problem.add_equation("dt(w) + dz(psi) + lift(tau_psi, -1) - (1/sigma)*theta_prime - laplacian_horizontal(w) = 0") # phi equation (prognostic)
problem.add_equation("dt(laplacian_horizontal(psi)) - dz(w) + lift(tau_w, -1) - laplacian2_horizontal(psi) + tau_psi_gauge = 0") # psi equation (prognostic)
problem.add_equation("dt(theta_prime) - (1/sigma)*laplacian_horizontal(theta_prime) = - w*dz(theta_bar)") # theta' equation (prognostic)
problem.add_equation("dt(theta_bar) - (1/sigma)*dz(dz(theta_bar)) + lift(tau_theta_bar, -2) + lift(tau_theta_bar_2, -1) = -dz(horizontal_mean(theta_prime*w)) + mu*horizontal_mean(w*H(w))") # theta_bar equation, diagnostic only
problem.add_equation("w(z=0) = 0")
problem.add_equation("w(z=1) = 0")
problem.add_equation("theta_bar(z=1) = 0")
problem.add_equation("theta_bar(z=0) = 0") # neutrally stable (i.e. Ra_tilde = 0)
problem.add_equation("integ(psi) = 0")

# Solver
solver = problem.build_solver(timestepper)
solver.print_subproblem_ranks()

# CFL
CFL = d3.CFL(solver, initial_dt=max_timestep, cadence=1, safety=0.5, threshold=0.05, max_change=1.5, min_change=0.5, max_dt=max_timestep)
CFL.add_velocity(u)

# Initial Conditions
theta_prime.fill_random('g', seed=42, distribution='normal', scale=10)
# theta_bar['g'] += Lz - z # Add linear background to theta bar

# Flow properties
flow = d3.GlobalFlowProperty(solver, cadence=10)
flow.add_property(w, name='w')
flow.add_property(dx(psi), name='v')

x_ = xbasis.global_grid(dist=dist, scale=1)
z_ = zbasis.global_grid(dist=dist, scale=1)
ug = theta_prime.allgather_data('g')
