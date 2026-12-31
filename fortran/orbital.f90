module gravmag_orbital
  use, intrinsic :: iso_c_binding, only: c_int, c_double
  implicit none
contains
  subroutine orbital_field(nobs, nbody, nq, radius_km, xyz_km, bodies, nodes, weights, field_nt, status) &
      bind(c, name="orbital_field")
    ! integrate constant cartesian magnetization over spherical block volumes
    ! coordinates and source depths use km, magnetization a/m, field output nt
    integer(c_int), value, intent(in) :: nobs, nbody, nq
    real(c_double), value, intent(in) :: radius_km
    real(c_double), intent(in) :: xyz_km(3,nobs), bodies(9,nbody), nodes(nq), weights(nq)
    real(c_double), intent(out) :: field_nt(3,nobs)
    integer(c_int), intent(out) :: status
    integer :: ibody, ilat, ilon, ir, iobs
    real(c_double) :: pi, radians, lat_half, lon_half, radius_half, radius_mid
    real(c_double) :: lat, lon, radial, volume, source(3), moment(3), delta(3), distance2, inverse3, dot

    pi = acos(-1.0_c_double)
    radians = pi / 180.0_c_double
    status = 0
    field_nt = 0.0_c_double
    if (nq < 1 .or. nobs < 1 .or. nbody < 1 .or. radius_km <= 0.0_c_double) then
      status = 1
      return
    end if
    do ibody = 1, nbody
      ! body order: latitude, longitude, latitude width, longitude width,
      ! top depth, thickness, mx, my, mz
      if (any(bodies(3:4,ibody) <= 0.0_c_double) .or. bodies(5,ibody) < 0.0_c_double .or. &
          bodies(6,ibody) <= 0.0_c_double .or. sum(bodies(5:6,ibody)) >= radius_km) then
        status = 1
        return
      end if
      lat_half = bodies(3,ibody) * radians * 0.5_c_double
      lon_half = bodies(4,ibody) * radians * 0.5_c_double
      radius_half = bodies(6,ibody) * 500.0_c_double
      radius_mid = (radius_km - bodies(5,ibody) - bodies(6,ibody) * 0.5_c_double) * 1000.0_c_double
      do ilat = 1, nq
        lat = bodies(1,ibody) * radians + lat_half * nodes(ilat)
        do ilon = 1, nq
          lon = bodies(2,ibody) * radians + lon_half * nodes(ilon)
          do ir = 1, nq
            radial = radius_mid + radius_half * nodes(ir)
            source = radial * [cos(lat)*cos(lon), cos(lat)*sin(lon), sin(lat)]
            volume = radial**2 * cos(lat) * lat_half * lon_half * radius_half &
                     * weights(ilat) * weights(ilon) * weights(ir)
            moment = bodies(7:9,ibody) * volume
            do iobs = 1, nobs
              delta = xyz_km(:,iobs) * 1000.0_c_double - source
              distance2 = sum(delta**2)
              if (distance2 <= 1.0e-12_c_double) then
                status = 2
                return
              end if
              inverse3 = 1.0_c_double / (distance2 * sqrt(distance2))
              dot = sum(moment * delta)
              ! mu0/(4*pi) times tesla-to-nt is 100
              field_nt(:,iobs) = field_nt(:,iobs) + 100.0_c_double * inverse3 &
                                * (3.0_c_double * dot * delta / distance2 - moment)
            end do
          end do
        end do
      end do
    end do
  end subroutine orbital_field

  subroutine dipole_field(nobs, nsource, xyz_km, source_xyz_km, moments_am2, field_nt, status) &
      bind(c, name="dipole_field")
    ! evaluate fitted point-dipole moments at new map or orbital positions
    ! use the same dipole kernel and si moment units as the equivalent-grid fitter
    integer(c_int), value, intent(in) :: nobs, nsource
    real(c_double), intent(in) :: xyz_km(3,nobs), source_xyz_km(3,nsource), moments_am2(3,nsource)
    real(c_double), intent(out) :: field_nt(3,nobs)
    integer(c_int), intent(out) :: status
    integer :: iobs, isource
    real(c_double) :: delta(3), distance2, inverse3, dot

    status = 0
    field_nt = 0.0_c_double
    if (nobs < 1 .or. nsource < 1) then
      status = 1
      return
    end if
    do isource = 1, nsource
      do iobs = 1, nobs
        delta = (xyz_km(:,iobs) - source_xyz_km(:,isource)) * 1000.0_c_double
        distance2 = sum(delta**2)
        if (distance2 <= 1.0e-12_c_double) then
          status = 2
          return
        end if
        inverse3 = 1.0_c_double / (distance2 * sqrt(distance2))
        dot = sum(moments_am2(:,isource) * delta)
        field_nt(:,iobs) = field_nt(:,iobs) + 100.0_c_double * inverse3 &
                          * (3.0_c_double * dot * delta / distance2 - moments_am2(:,isource))
      end do
    end do
  end subroutine dipole_field
  subroutine dipole_kernel(nobs, nsource, xyz_km, source_xyz_km, kernel, status) &
      bind(c, name="dipole_kernel")
    ! Field in nT per unit point-dipole moment (A m^2), planet-fixed XYZ.
    ! B = mu0/(4 pi) * (3 (m.d) d / |d|^2 - m) / |d|^3 with d in metres.
    ! Kernel layout matches a C-contiguous Python (nobs,3,nsource,3) array:
    ! observed field component, source, moment component.
    integer(c_int), value, intent(in) :: nobs, nsource
    real(c_double), intent(in) :: xyz_km(3,nobs), source_xyz_km(3,nsource)
    real(c_double), intent(out) :: kernel(3,nsource,3,nobs)
    integer(c_int), intent(out) :: status
    integer :: i, j, a, b
    real(c_double) :: delta(3), distance2, scale
    status = 0
    kernel = 0.0_c_double
    if (nobs < 1 .or. nsource < 1) then
      status = 1
      return
    end if
    do i = 1, nobs
      do j = 1, nsource
        delta = (xyz_km(:,i) - source_xyz_km(:,j)) * 1000.0_c_double
        distance2 = sum(delta**2)
        if (distance2 <= 1.0e-12_c_double) then
          status = 2
          return
        end if
        ! mu0/(4*pi) times tesla-to-nt is 100
        scale = 100.0_c_double / (distance2 * sqrt(distance2))
        do a = 1, 3
          do b = 1, 3
            kernel(b,j,a,i) = scale * 3.0_c_double * delta(a) * delta(b) / distance2
          end do
          kernel(a,j,a,i) = kernel(a,j,a,i) - scale
        end do
      end do
    end do
  end subroutine dipole_kernel

  subroutine monopole_kernel(nobs, nsource, xyz_km, source_xyz_km, kernel, status) &
      bind(c, name="monopole_kernel")
    ! Equivalent magnetic charges q in nT km^2: B=q*(x-s)/|x-s|^3.
    ! Kernel layout matches a C-contiguous Python (nobs,3,nsource) array.
    integer(c_int), value, intent(in) :: nobs, nsource
    real(c_double), intent(in) :: xyz_km(3,nobs), source_xyz_km(3,nsource)
    real(c_double), intent(out) :: kernel(nsource,3,nobs)
    integer(c_int), intent(out) :: status
    integer :: i, j
    real(c_double) :: delta(3), distance2
    status = 0
    kernel = 0.0_c_double
    if (nobs < 1 .or. nsource < 1) then
      status = 1
      return
    end if
    do i = 1, nobs
      do j = 1, nsource
        delta = xyz_km(:,i) - source_xyz_km(:,j)
        distance2 = sum(delta**2)
        if (distance2 <= 1.0e-18_c_double) then
          status = 2
          return
        end if
        kernel(j,:,i) = delta / (distance2 * sqrt(distance2))
      end do
    end do
  end subroutine monopole_kernel

  subroutine gravity_kernel(nobs, ncell, nq, stations, cells, nodes, weights, kernel) &
      bind(c, name="gravity_kernel")
    ! Downward radial acceleration in mGal per kg/m^3. Angles in radians,
    ! radii in metres. Nodes and weights are already mapped to [0,1].
    integer(c_int), value :: nobs, ncell, nq
    real(c_double), intent(in) :: stations(3,nobs), cells(6,ncell), nodes(nq), weights(nq)
    real(c_double), intent(out) :: kernel(ncell,nobs)
    integer :: i, j, a, b, k, l, m, face
    real(c_double) :: lat, lon, r, gap, origin(2), extent(3), u(3), offset(2), pi
    real(c_double) :: clat, coslat, hav, dr, dv, contrib, total, jac
    real(c_double), parameter :: g = 6.67430e-6_c_double
    pi = acos(-1.0_c_double)
    do i = 1, nobs
      lat = stations(1,i)
      lon = stations(2,i)
      r = stations(3,i)
      clat = cos(lat)
      do j = 1, ncell
        ! Latitude and longitude offsets to the southwest corner, in the cell's longitude branch.
        offset(1) = cells(1,j) - lat
        offset(2) = modulo(cells(2,j) - lon + cells(5,j)/2 + pi, 2*pi) - pi - cells(5,j)/2
        extent = cells(4:6,j)
        gap = max(0.0_c_double, r - cells(3,j))
        total = 0
        if (gap < extent(3)*0.1_c_double .and. all(offset <= 1e-14_c_double) .and. &
            all(offset + extent(:2) >= -1e-14_c_double)) then
          ! Split at the station's projection. In each subcell, partition the
          ! unit cube by its largest coordinate. The t^2 Jacobian cancels
          ! the inverse-square singularity at the corner (Duffy transform).
          do a = 0, 1
            do b = 0, 1
              origin = offset + [a,b]*extent(:2)
              if (any(abs(origin) <= 1e-14_c_double)) cycle
              jac = abs(product(origin))*extent(3)
              do face = 1, 3
                do k = 1, nq
                  u(face) = nodes(k)
                  do l = 1, nq
                    u(mod(face,3)+1) = nodes(k)*nodes(l)
                    do m = 1, nq
                      u(mod(face+1,3)+1) = nodes(k)*nodes(m)
                      coslat = cos(lat+origin(1)*u(1))
                      hav = sin(origin(1)*u(1)/2)**2 + clat*coslat*sin(origin(2)*u(2)/2)**2
                      dr = gap + extent(3)*u(3)
                      dv = jac*nodes(k)**2*coslat*weights(k)*weights(l)*weights(m)
                      total = total + dv*radial(r,dr,hav)
                    end do
                  end do
                end do
              end do
            end do
          end do
        else
          jac = product(extent)
          do k = 1, nq
            coslat = cos(cells(1,j) + extent(1)*nodes(k))
            do l = 1, nq
              hav = sin((offset(1)+extent(1)*nodes(k))/2)**2 + &
                    clat*coslat*sin((offset(2)+extent(2)*nodes(l))/2)**2
              contrib = 0
              do m = 1, nq
                dr = gap + extent(3)*nodes(m)
                contrib = contrib + weights(m)*radial(r,dr,hav)
              end do
              total = total + jac*coslat*weights(k)*weights(l)*contrib
            end do
          end do
        end if
        kernel(j,i) = g*total
      end do
    end do
  contains
    pure real(c_double) function radial(ro,delta,h)
      ! Haversine separation avoids subtracting nearly equal Earth-scale coordinates.
      real(c_double), intent(in) :: ro, delta, h
      real(c_double) :: rs, d2
      rs = ro-delta
      d2 = delta**2 + 4*ro*rs*h
      radial = rs**2*(delta+2*rs*h)/(d2*sqrt(d2))
    end function radial
  end subroutine gravity_kernel

  subroutine solid_field(nobs, nq, xyz, shape, mag, nodes, weights, field) bind(c, name="solid_field")
    ! Uniform vertical extrusion in local east, north, up. Integrate the
    ! magnetic surface charge on the vertical sides analytically in z.
    ! Its x and y columns determine the whole field tensor by symmetry and
    ! div B = 0. Only a 1-D integral around the footprint remains.
    integer(c_int), value :: nobs, nq
    real(c_double), intent(in) :: xyz(3,nobs), shape(6), mag(3), nodes(nq), weights(nq)
    real(c_double), intent(out) :: field(3,nobs)
    real(c_double), parameter :: pi = acos(-1.0_c_double)
    real(c_double) :: a, b, half_h, phi, span, x, y, z, bottom, top, radius, jump
    real(c_double) :: tensor(3,2), p(2), q(2), xy
    integer :: i
    logical :: inside

    ! shape: rectangular flag, half widths or inner/outer radii, height, start, span (rad)
    a = shape(2)
    b = shape(3)
    half_h = shape(4)/2
    phi = shape(5)
    span = shape(6)
    do i = 1, nobs
      x = xyz(1,i)
      y = xyz(2,i)
      z = xyz(3,i)
      bottom = z + half_h
      top = z - half_h
      tensor = 0
      if (shape(1) > 0) then
        inside = abs(x) < a .and. abs(y) < b
        call edge([a,-b], [a,b])
        call edge([a,b], [-a,b])
        call edge([-a,b], [-a,-b])
        call edge([-a,-b], [a,-b])
      else
        radius = hypot(x,y)
        inside = radius >= a .and. radius < b
        call arc(b, phi, span)
        if (a > 0) call arc(a, phi+span, -span)
        if (span < 2*pi) then
          inside = inside .and. modulo(atan2(y,x)-phi, 2*pi) < span
          p = [cos(phi), sin(phi)]
          q = [cos(phi+span), sin(phi+span)]
          call edge(a*p, b*p)
          call edge(b*q, a*q)
        end if
      end if
      ! Trace of the H tensor is -4*pi in the body and zero outside.
      ! Convert H to B/mu0 by adding M inside. At a cap take the mean.
      jump = 0
      if (inside .and. abs(z) < half_h) jump = 4*pi
      if (inside .and. abs(z) == half_h) jump = 2*pi
      xy = (tensor(1,2)+tensor(2,1))/2
      field(1,i) = (tensor(1,1)+jump)*mag(1) + xy*mag(2) + tensor(3,1)*mag(3)
      field(2,i) = xy*mag(1) + (tensor(2,2)+jump)*mag(2) + tensor(3,2)*mag(3)
      field(3,i) = dot_product(tensor(3,:),mag(:2)) - (tensor(1,1)+tensor(2,2))*mag(3)
    end do
  contains
    subroutine accumulate(dx, dy, nx, ny)
      ! (nx,ny) is outward normal times weighted arc length.
      real(c_double), intent(in) :: dx, dy, nx, ny
      real(c_double) :: r2, rb, rt, k, v(3)
      r2 = dx*dx + dy*dy
      rb = sqrt(r2 + bottom**2)
      rt = sqrt(r2 + top**2)
      if (bottom*top > 0) then
        ! Rationalize the difference even directly above a side.
        k = 2*z*shape(4)/(rb*rt*(bottom*rt + top*rb))
      else
        k = (bottom/rb - top/rt)/r2
      end if
      v = [k*dx, k*dy, 2*z*shape(4)/(rb*rt*(rb+rt))]
      tensor(:,1) = tensor(:,1) + nx*v
      tensor(:,2) = tensor(:,2) + ny*v
    end subroutine

    logical function refine(mid, length)
      ! Resolve close encounters with the side without oversampling distant edges.
      real(c_double), intent(in) :: mid(2), length
      real(c_double) :: distance2
      distance2 = (x-mid(1))**2 + (y-mid(2))**2 + max(0.0_c_double, abs(z)-half_h)**2
      refine = length**2 > distance2 .and. length > 1e-12_c_double*max(a,b)
    end function

    recursive subroutine edge(first, last)
      real(c_double), intent(in) :: first(2), last(2)
      real(c_double) :: mid(2), delta(2), point(2)
      integer :: j
      mid = (first+last)/2
      delta = (last-first)/2
      if (refine(mid, 2*hypot(delta(1),delta(2)))) then
        call edge(first, mid)
        call edge(mid, last)
      else
        do j = 1, nq
          point = mid + nodes(j)*delta
          call accumulate(x-point(1), y-point(2), delta(2)*weights(j), -delta(1)*weights(j))
        end do
      end if
    end subroutine

    recursive subroutine arc(r, start, angle)
      real(c_double), intent(in) :: r, start, angle
      real(c_double) :: mid, theta, point(2), w
      integer :: j
      mid = start + angle/2
      if (abs(angle) > pi .or. refine(r*[cos(mid),sin(mid)], abs(r*angle))) then
        call arc(r, start, angle/2)
        call arc(r, mid, angle/2)
      else
        do j = 1, nq
          theta = mid + nodes(j)*angle/2
          point = r*[cos(theta),sin(theta)]
          w = weights(j)*angle/2
          call accumulate(x-point(1), y-point(2), point(1)*w, point(2)*w)
        end do
      end if
    end subroutine
  end subroutine solid_field

end module gravmag_orbital
