import numpy as np
import scipy
import matplotlib.pyplot as plt

#params
hx = 0.01 # spatial step size x direction
hy = hx # spatial step size y direction
dt = 0.1 # time step size

res = [100,100] # grid resolution
fT = 10 # final time

nu = 1 # viscocity

def divergence(u, i, j, h):
    hx, hy = h
    div = (u[0, i, j]-u[0,i-1,j])/hx+(u[1,i,j]-u[1,i,j-1])/hy
    return div

def pGradient(p, i, j, h):
    hx, hy = h
    dpdx = (p[i+1,j]-p[i,j])/hx
    dpdy = (p[i,j+1]-p[i,j])/hy
    return np.array([dpdx,dpdy])

def diffusion(u, i, j, h):
    hx, hy = h
    lapU = (u[0,i+1,j]-2*u[0,i,j]+u[0, i-1, j])/hx**2 + (u[0,i,j+1]-2*u[0,i,j]+u[0, i, j-1])/hy**2
    lapV = (u[1,i, j+1]-2*u[1,i,j]+u[1,i,j+1])/hy**2 + (u[1, i+1, j]-2*u[1,i,j]+u[1, i-1, j])/hx**2
    return np.array([lapU, lapV])

def convection(u, i, j, h):
    hx, hy = h

    uApprox = [1/4*(u[0,i,j+1]+u[0,i-1,j+1])+u[0,i,j]+u[0,i-1,j],
               1/4*(u[1,i+1,j]+u[1,i,j])+u[1,i+1,j-1]+u[1,i,j-1]]

    uConv = (u[0,i,j]*(u[0,i+1,j]-u[0,i-1,j])+uApprox[1]*(u[0,i,j+1]-u[0,i,j-1]))/(2*hx)
    vConv = (uApprox[0]*(u[1,i+1,j]-u[1,i-1,j])+u[1,i,j]*(u[1,i,j+1]-u[1,i,j-1]))/(2*hy)
    return np.array([uConv, vConv])