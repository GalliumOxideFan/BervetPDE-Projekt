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

def velocity_BC(u, v, H, L, U, problem, stepsize = np.array([0,0]), predictor = False):
    N1 = u.shape[0]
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
    elif problem == 'step':
    # Stationary block in botom left corner
        stepsizeX,stepsizeY = stepsize
        # Parabolic inlet velocity
        Hin = H - stepsizeY
        y = (np.arange(N2) + 0.5) * H / N2 
        u[0, :] = 4 * U * ((y-stepsizeY) / Hin) * (1 - (y-stepsizeY) / Hin)
        # Approximate outlet condition, imposed only during prediction
        if predictor:
            u[-1, :] = u[-2, :]
        # Normal velocities at step faces
        u[:int(stepsizeX*N1/L),:int(stepsizeY*N2/H)] = 0.0
        v[:int(stepsizeX*N1/L),:int(stepsizeY*N2/H)] = 0.0

def ghost_values(u, v, U, problem, Is, Js):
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
    elif problem == 'channel' or problem == 'step':
        # Stationary top wall: u = 0
        ug[:, -1] = -u[:, -1]
        # Outlet: dv/dx = 0
        vg[-1, :] = -v[-1, :]
        if problem == 'step':
            ug[:Is, Js] = u[:Is, Js+1]
            vg[Is, :Js] = v[Is+1, :Js]
    return ug, vg

def prediction_step(u, v, p, h, H, L, U, rho, nu, dt, problem, stepsize):
    N1, N2 = p.shape
    h1,h2=h
    Is = int(stepsize[0]/h1)
    Js = int(stepsize[1]/h2)
    # -------------------------------------------------
    4
    # Step 1: Evaluate spatial differential operators
    # -------------------------------------------------
    ug, vg = ghost_values(u, v, U, problem, Is, Js)
    Cu, Cv = convection(u, v, ug, vg, h)
    Lu, Lv = diffusion(u, v, ug, vg, h)
    px, py = pGradient(p, h)
    # -------------------------------------------------
    # Step 2: Prediction
    # -------------------------------------------------
    us = u.copy()
    vs = v.copy()
    us[1:-1, :] = u[1:-1, :] + dt * (-Cu - px/rho + nu*Lu)
    vs[:, 1:-1] = v[:, 1:-1] + dt * (-Cv - py/rho + nu*Lv)
    # Impose boundary conditions on predicted velocities
    velocity_BC(us, vs, H, L, U, problem, stepsize, predictor = True)
    return us, vs

def projection_step(us, vs, p, h, H, L, U, rho, nu, dt, solve_poisson, problem, stepsize):
    N1, N2 = p.shape
    h1,h2=h
    # Divergence before projection
    div_star = divergence(us, vs, h)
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
    phix, phiy = pGradient(phi, h)
    un = us.copy()
    vn = vs.copy()
    un[1:-1, :] = us[1:-1, :] - (dt/rho)*phix
    vn[:, 1:-1] = vs[:, 1:-1] - (dt/rho)*phiy
    # Correct the outlet normal velocity
    if problem == 'channel'or problem == 'step':
        un[-1, :] = us[-1, :] + (2*dt/(rho*h1)) * phi[-1, :]
    # Preserve prescribed normal velocities
    velocity_BC(un, vn, H, L, U, problem, stepsize, predictor = False)
    # -------------------------------------------------
    # Pressure update
    # -------------------------------------------------
    pn = p + phi
    # Divergence after projection
    div_new = divergence(un, vn, h)
    return un, vn, pn, div_star, div_new

def Poisson(Nx, Ny, hx, hy, problem, Is, Js):
    N = Nx*Ny
    A = scipy.sparse.lil_matrix((N,N))

    ax = 1 / hx**2
    ay = 1 / hy**2

    for j in range(Ny):
        for i in range(Nx):
            k = i + Nx*j

            # West neighbor
            if i > 0:
                A[k, k-1] = ax
                A[k, k] -= ax
            # East neighbor
            if i < Nx-1:
                A[k, k+1] = ax
                A[k, k] -= ax

            elif problem == 'channel' or problem == 'step': # Dirichlet condition: phi = 0 at outlet
                A[k, k] -= 2*ax

            # South neighbor
            if j > 0:
                A[k, k-Nx] = ay
                A[k, k] -= ay
            # North neighbor
            if j < Ny-1:
                A[k, k+Nx] = ay
                A[k, k] -= ay

            if problem == 'step':
                if j <= Js and i <= Is:
                    A[k,k] = 0.0

    # Remove the constant null space for the cavity
    if problem == 'cavity':
        A[0, :] = 0.0
        A[0, 0] = 1.0


    

    # convert A to csc format and return it
    return A.tocsc()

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

def simulate(gridSize, N, tStop, p0, f0, problemType, U, nu, rho, stepsize = np.array([0,0])):
    def initialise(gridSize, N, f0, p0):
        Lx, Ly = gridSize
        Nx,Ny=N
        h, Xp, Yp, Xu, Yu, Xv, Yv = MAC(Lx, Ly, Nx, Ny)
        v = f0(Xv,Yv)
        u = f0(Xu,Yu)
        p = p0(Xp,Yp)
        return h, u, v, p

    def solvePoisson(rhs):
        # Ax = rhs
        x = scipy.sparse.linalg.spsolve(A,rhs)
        return x

    h, u, v, p = initialise(gridSize, N, f0, p0)
    A = Poisson(N[0],N[1],h[0],h[1],problemType, stepsize[0]/h[0], stepsize[1]/h[1])

    t = [0]
    Lx, Ly = gridSize
    divMaxStar = []
    divMax = []
    Emass = []

    while t[-1]<tStop:
        dt = time_step(u,v,h,nu)
        H = Ly

        #Qin = h[1]*np.sum(u[1,:])
        #Qout = h[1]*np.sum(u[Lx+1,:])
        #Emass.append(np.abs(Qout-Qin)/np.abs(Qin))
        
        uStar, vStar = prediction_step(u,v,p,h,H,Lx,U,rho,nu,dt,problemType,stepsize)
        u, v, p, divStar, divNew = projection_step(uStar,vStar,p,h,H,Lx,U,rho,nu,dt,solvePoisson,problemType,stepsize)
        divMax.append(divNew)
        divMaxStar.append(divStar)
        
        t.append(t[-1]+dt)
    return u, v, divMax,divMaxStar, t

def plotDiv(divMax,divMaxStar, t):
    plt.plot(t, divMax)
    plt.plot(t, divMaxStar)
    plt.show()

def velPlot(u,v, x, y, rho):
    uCentered = 1/2*(u[1:,:]+u[:-1,:])
    vCentered = 1/2*(v[:,1:]+v[:,:-1])
    print(x.shape, uCentered.shape,vCentered.shape)
    plt.streamplot(x, y, uCentered.T, vCentered.T, rho)
    plt.show()












########################
# Example problem 1
# def f0(x,y):
#     return np.zeros(x.shape)
# def p0(x,y):
#     return np.zeros(x.shape)
# gridSize = np.array([1,1])
# nu = 0.004
# rho = 1
# U = 1
# N = [100,100]
# tStop = 0.3
# u, v, divMax, divStarMax, t = simulate(gridSize, N,tStop,p0,f0,'channel',U,nu,rho)
# velPlot(u,v,np.linspace(0, gridSize[0], N[0]),np.linspace(0, gridSize[1], N[1]),rho)


########################
# Example problem 2
def f0(x,y):
    return np.zeros(x.shape)
def p0(x,y):
    return np.zeros(x.shape)
gridSize = np.array([6,1])
stepsize = np.array([1,0.5])
nu = 0.004
rho = 1
U = 1
N = [100,100]
tStop = 0.3
u, v, divMax, divStarMax, t = simulate(gridSize, N,tStop,p0,f0,'step',U,nu,rho,stepsize)
velPlot(u,v,np.linspace(0, gridSize[0], N[0]),np.linspace(0, gridSize[1], N[1]),rho)