import numpy as np
import scipy
import matplotlib.pyplot as plt

def MAC(Lx,Ly,Nx,Ny):
    # Define MAC grid
    hx = Lx/Nx
    hy = Ly/Ny
    h = np.array([hx,hy])
    # Create cell faced coordinates
    xf = np.linspace(0,Lx,Nx+1)
    yf = np.linspace(0,Ly,Ny+1)
    # Create cell centered coordinates
    xc = np.linspace(hx/2,Lx-hx/2,Nx)
    yc = np.linspace(hy/2,Ly-hy/2,Ny)
    # Create meshgrids for preassure, horizontal velocity and vertical veolocity
    Xp,Yp = np.meshgrid(xc,yc,indexing='ij')
    Xu,Yu = np.meshgrid(xf,yc,indexing='ij')
    Xv,Yv = np.meshgrid(xc,yf,indexing='ij')
    return h, Xp, Yp, Xu, Yu, Xv, Yv



def divergence(u, v, h): 
    h1, h2 = h
    ux = (u[1:, :] - u[:-1, :]) / h1
    vy = (v[:, 1:] - v[:, :-1]) / h2
    return ux + vy

def pGradient(p, h):
    h1, h2 = h
    px = (p[1:, :] - p[:-1, :]) / h1
    py = (p[:, 1:] - p[:, :-1]) / h2
    return px, py

def diffusion(u, v, ug, vg, h):
    h1,h2=h
    # Horizontal velocity
    uxx = (u[2:, :] - 2*u[1:-1, :] + u[:-2, :]) / h1**2
    uyy = (ug[1:-1, 2:] - 2*ug[1:-1, 1:-1] + ug[1:-1, :-2]) / h2**2
    # Vertical velocity
    vxx = (vg[2:, 1:-1] - 2*vg[1:-1, 1:-1] + vg[:-2, 1:-1]) / h1**2
    vyy = (v[:, 2:] - 2*v[:, 1:-1] + v[:, :-2]) / h2**2
    return uxx + uyy, vxx + vyy

def convection(u, v, ug, vg, h):
    h1, h2 = h
    # Derivatives of u at interior u-locations
    ux = (u[2:, :] - u[:-2, :]) / (2*h1)
    uy = (ug[1:-1, 2:] - ug[1:-1, :-2]) / (2*h2)
    # Interpolate v to u-locations
    v_at_uloc = 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])
    Cu = u[1:-1, :] * ux + v_at_uloc * uy
    # Derivatives of v at interior v-locations
    vx = (vg[2:, 1:-1] - vg[:-2, 1:-1]) / (2*h1)
    vy = (v[:, 2:] - v[:, :-2]) / (2*h2)
    # Interpolate u to v-locations
    u_at_vloc = 0.25 * (u[:-1, :-1] + u[1:, :-1] + u[:-1, 1:] + u[1:, 1:])
    Cv = u_at_vloc * vx + v[:, 1:-1] * vy
    return Cu, Cv

def velocity_BC(u, v, H, U, problem, predictor = False):
    N2 = u.shape[1]
    # Normal velocity at bottom and top walls
    v[:, 0] = 0.0
    v[:, -1] = 0.0
    if problem == 'cavity':
    # Stationary left and right walls
        u[0, :] = 0.0
        u[-1, :] = 0.0
    elif problem == 'channel':
        # Parabolic inlet velocity
        y = (np.arange(N2) + 0.5) * H / N2
        u[0, :] = 4 * U * (y / H) * (1 - y / H)
        # Approximate outlet condition, imposed only during prediction
    if predictor:
        u[-1, :] = u[-2, :]

def ghost_values(u, v, U, problem):
    N1 = v.shape[0]
    N2 = u.shape[1]
    # Add ghost layers in the y-direction for u
    ug = np.zeros((N1 + 1, N2 + 2))
    ug[:, 1:-1] = u
    # Add ghost layers in the x-direction for v
    vg = np.zeros((N1 + 2, N2 + 1))
    vg[1:-1, :] = v
    # Bottom wall: u = 0
    ug[:, 0] = -u[:, 0]
    # Left wall or inlet: v = 0
    vg[0, :] = -v[0, :]
    if problem =='cavity':
        # Moving top wall: u = U
        ug[:, -1] = 2 * U - u[:, -1]
        # Stationary right wall: v = 0
        vg[-1, :] = -v[-1, :]
    elif problem == 'channel':
        # Stationary top wall: u = 0
        ug[:, -1] = -u[:, -1]
        # Outlet: dv/dx = 0
        vg[-1, :] = v[-1, :]
    return ug, vg

def predictoin_step(u, v, p, h, H, U, rho, nu, dt, problem):
    N1, N2 = p.shape
    h1,h2=h
    # -------------------------------------------------
    4
    # Step 1: Evaluate spatial differential operators
    # -------------------------------------------------
    ug, vg = ghost_values(u, v, U, problem)
    Cu, Cv = convection(u, v, ug, vg, h1, h2)
    Lu, Lv = diffusion(u, v, ug, vg, h1, h2)
    px, py = pGradient(p, h1, h2)
    # -------------------------------------------------
    # Step 2: Prediction
    # -------------------------------------------------
    us = u.copy()
    vs = v.copy()
    us[1:-1, :] = u[1:-1, :] + dt * (-Cu - px/rho + nu*Lu)
    vs[:, 1:-1] = v[:, 1:-1] + dt * (-Cv - py/rho + nu*Lv)
    # Impose boundary conditions on predicted velocities
    velocity_BC(us, vs, H, U, problem, predictor = True)
    return us, vs

def step(u,t, dt, h, rho, nu, p, f):
    u = u[:,:,:,t]
    hx, hy = h
    def predic(u,i,j):
        uStar = u[0,i,j]-dt*convection(u,i,j,h)[0]-dt/rho*pGradient(p,i,j,h)+dt*f-nu*dt*diffusion(u,i,j,h)
        return uStar
    
    def uUpdate(u, uStar,i,j):
        phi = Poisson(uStar)
        uNew = [uStar[0,i,j]-dt/(2*hx*rho)*(phi[i+1,j]-phi[i-1,j]),
                uStar[1,i,j]-dt/(2*hy*rho)*(phi[i,j+1]-phi[i,j-1])]
        return uNew

    def pUpdate(p, phi, i, j):
        pNew = p[i,j]+phi[i,j]
        return pNew
    return


def Poisson(u_star):
    N = res[0]
    T = scipy.sparse.diags([np.ones(N-1), -2*np.ones(N), np.ones(N-1)],
    [-1,0,1], format="csc")                
    I = scipy.sparse.eye(N, format='csc')
    L = scipy.sparse.kron(T, I) + scipy.sparse.kron(I, T) # Sparse matrix for phi coeffs

    RHS = np.zeros((N,N))
    for j in range(N):
        for i in range(N):
            RHS[i,j] = - u_star[0,i,j] + u_star[0,i+1,j] - u_star[1,i,j] + u_star[1,i,j+1]
    RHS = RHS.flatten() # Right hand side of linear system, not taking BC into account

    phi = scipy.sparse.linalg.spsolve(L,RHS) # Solve linear system for phi
    phi = phi.reshape((N,N))
    return phi 

def projection_step(us, vs, p, h, H, U, rho, nu, dt, solve_poisson, problem):
    N1, N2 = p.shape
    h1,h2=h
    # Divergence before projection
    div_star = divergence(us, vs, h1, h2)
    # -------------------------------------------------
    # Solving Poisson equation
    # -------------------------------------------------
    b = (rho/dt) * div_star
    # Convert the 2D array to a vector
    rhs = b.flatten(order='F')
    # Pressure reference for pure Neumann conditions
    if problem == 'cavity':
        rhs[0] = 0.0
        # Solve the Poisson equation
        phi = solve_poisson(rhs)
        # Convert the solution back to a 2D array
        phi = phi.reshape((N1, N2), order='F')
        # -------------------------------------------------
        # Velocity correction
        # -------------------------------------------------
        phix, phiy = pGradient(phi, h1, h2)
        un = us.copy()
        vn = vs.copy()
        un[1:-1, :] = us[1:-1, :] - (dt/rho)*phix
        vn[:, 1:-1] = vs[:, 1:-1] - (dt/rho)*phiy
    # Correct the outlet normal velocity
    if problem == 'channel':
        un[-1, :] = us[-1, :] + (2*dt/(rho*h1)) * phi[-1, :]
        # Preserve prescribed normal velocities
        velocity_BC(un, vn, H, U, problem, predictor = False)
        # -------------------------------------------------
        # Pressure update
        # -------------------------------------------------
        pn = p + phi
        # Divergence after projection
        div_new = divergence(un, vn, h1, h2)
    return un, vn, pn, div_star, div_new

def time_step(u, v, h, nu, C = 0.5):
    h1,h2=h
    umax = np.max(np.abs(u))
    vmax = np.max(np.abs(v))
    # Convective restriction
    speed = umax/h1 + vmax/h2
    dt_conv = 1/speed if speed > 0 else np.inf
    # Diffusive restriction
    dt_diff = 1 / (2*nu*(1/h1**2 + 1/h2**2))
    # Additional convection-diffusion restriction
    speed2 = umax**2 + vmax**2
    dt_cd = 2*nu/speed2 if speed2 > 0 else np.inf
    dt = C * min(dt_conv, dt_diff, dt_cd)
    return dt

def simulate(gridSize, N, dt, tStop, u0, v0, p0):
    #params
    fT = 10 # final time
    nu = 1 # viscocity
    rho = 1 # density

    def initialise(gridSize, N):
        Lx, Ly = gridSize
        Nx,Ny=N
        h, Xp, Yp, Xu, Yu, Xv, Yv = MAC(Lx, Ly, Nx, Ny)
    