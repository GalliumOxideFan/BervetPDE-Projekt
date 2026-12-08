import numpy as np
import scipy
import matplotlib.pyplot as plt

# Define MAC grid
Lx = 1
Ly = 1
Nx = 10
Ny = 10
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

fT = 10 # final time

nu = 1 # viscocity
rho = 1 # density

def divergence(u, i, j, t, h): 
    hx, hy = h
    # i is the point -1/2 from i,j.
    div = (u[0, i+1, j, t]-u[0,i,j,t])/hx+(u[1,i,j+1,t]-u[1,i,j,t])/hy
    return div

def pGradient(p, i, j, t, h):
    hx, hy = h
    dpdx = (p[i+1,j,t]-p[i,j,t])/hx
    dpdy = (p[i,j+1,t]-p[i,j,t])/hy
    return np.array([dpdx,dpdy])

def diffusion(u, i, j,t, h):
    hx, hy = h
    u = u[:,:,:,t]
    lapU = (u[0,i+1,j]-2*u[0,i,j]+u[0, i-1, j])/hx**2 + (u[0,i,j+1]-2*u[0,i,j]+u[0, i, j-1])/hy**2
    lapV = (u[1,i, j+1]-2*u[1,i,j]+u[1,i,j+1])/hy**2 + (u[1, i+1, j]-2*u[1,i,j]+u[1, i-1, j])/hx**2
    return np.array([lapU, lapV])

def convection(u, i, j, t, h):
    hx, hy = h
    u = u[:,:,:,t]
    uApprox = [1/4*(u[0,i,j+1]+u[0,i-1,j+1])+u[0,i,j]+u[0,i-1,j],
               1/4*(u[1,i+1,j]+u[1,i,j])+u[1,i+1,j-1]+u[1,i,j-1]]

    uConv = (u[0,i,j]*(u[0,i+1,j]-u[0,i-1,j])+uApprox[1]*(u[0,i,j+1]-u[0,i,j-1]))/(2*hx)
    vConv = (uApprox[0]*(u[1,i+1,j]-u[1,i-1,j])+u[1,i,j]*(u[1,i,j+1]-u[1,i,j-1]))/(2*hy)
    return np.array([uConv, vConv])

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