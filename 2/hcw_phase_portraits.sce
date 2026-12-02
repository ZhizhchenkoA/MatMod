// Задание 2. Независимые изменения четырёх элементов ведомой орбиты.
clear;
clc;

function c = cross3(a, b)
    c = [a(2)*b(3)-a(3)*b(2);
         a(3)*b(1)-a(1)*b(3);
         a(1)*b(2)-a(2)*b(1)];
endfunction

function [r, v] = orbit_state(a, e, inc, raan, argp, nu, mu)
    // Кеплеровы элементы -> положение и скорость в ИСК.
    p = a*(1-e^2);
    u = argp+nu;
    er = [cos(raan)*cos(u)-sin(raan)*sin(u)*cos(inc);
          sin(raan)*cos(u)+cos(raan)*sin(u)*cos(inc);
          sin(u)*sin(inc)];
    et = [-cos(raan)*sin(u)-sin(raan)*cos(u)*cos(inc);
          -sin(raan)*sin(u)+cos(raan)*cos(u)*cos(inc);
          cos(u)*sin(inc)];
    r = p/(1+e*cos(nu))*er;
    v = sqrt(mu/p)*(e*sin(nu)*er+(1+e*cos(nu))*et);
endfunction

function ds = gravity(t, s)
    mu = 398600.4418;
    ds = [s(4:6); -mu*s(1:3)/norm(s(1:3))^3];
endfunction

// Опорная орбита и общая эпоха: M=0 при t=0.
mu = 398600.4418;
a0 = 7000;
e0 = 0;
i0 = 51.6*%pi/180;
node0 = 30*%pi/180;
argp0 = 0;
nuGridDeg = [0 90 180 270];
n = sqrt(mu/a0^3);
period = 2*%pi/n;
time = linspace(0, 2*period, 721);
theta = n*time;

// Нулевое значение является общей точкой сравнения. Все остальные
// элементы ведомого аппарата совпадают с опорными в начальную эпоху.
values = [0 0.1 1 10 100;             // delta a, км
          0 0.0001 0.001 0.01 0.05;  // e ведомого
          0 0.001 0.01 0.1 1;        // delta i, град
          0 0.001 0.01 0.1 1];       // delta Omega, град
names = ["a" "e" "i" "Omega"];
units = ["км" "" "град" "град"];
root = get_absolute_file_path("hcw_phase_portraits.sce");
out = fullfile(root, "element_results");
if ~isdir(out) then
    mkdir(out);
end
fileId = mopen(fullfile(out, "summary.csv"), "wt");
mfprintf(fileId, "element,delta,nu_deg,x0_km,y0_km,z0_km,vx0_km_s,vy0_km_s,vz0_km_s,C_km_s,max_rho_km,max_rho_over_a,max_error_km\n");

for element = 1:4
    for k = 1:5
      for phase = 1:length(nuGridDeg)
        nu0 = nuGridDeg(phase)*%pi/180;
        delta = values(element, k);
        a = a0;
        e = e0;
        inc = i0;
        node = node0;
        if element == 1 then
            a = a0 + delta;
        elseif element == 2 then
            e = delta;
        elseif element == 3 then
            inc = i0 + delta*%pi/180;
        else
            node = node0 + delta*%pi/180;
        end

        // Общая эпоха t=0 и tau=-nu0/n. Для ведомой орбиты с другим a
        // среднее движение отличается, поэтому M_dep = sqrt(mu/a^3)*(0-tau).
        meanDep = sqrt(mu/a^3)*nu0/n;
        E = meanDep;
        for iteration = 1:12
            E = E - (E-e*sin(E)-meanDep)/(1-e*cos(E));
        end
        nuDep = 2*atan(sqrt(1+e)*sin(E/2), sqrt(1-e)*cos(E/2));
        [rRef, vRef] = orbit_state(a0, e0, i0, node0, argp0, nu0, mu);
        [rDep, vDep] = orbit_state(a, e, inc, node, argp0, nuDep, mu);
        R = rRef/norm(rRef);
        N = cross3(rRef, vRef); N = N/norm(N);
        T = cross3(N, R);
        Q = [R T N];
        ref = ode([rRef; vRef], 0, time, 1d-11, 1d-11, gravity);
        rho0 = Q'*(rDep-rRef);
        vel0 = Q'*(vDep-vRef)-cross3([0; 0; n], rho0);
        x0 = rho0(1); y0 = rho0(2); z0 = rho0(3);
        vx0 = vel0(1); vy0 = vel0(2); vz0 = vel0(3);

        // Аналитическое решение ХКУ без изменения начальных условий.
        x = (4-3*cos(theta))*x0 + sin(theta)/n*vx0 + 2*(1-cos(theta))/n*vy0;
        y = y0 + 6*(sin(theta)-theta)*x0 - 2*(1-cos(theta))/n*vx0 + (4*sin(theta)-3*theta)/n*vy0;
        z = z0*cos(theta) + vz0/n*sin(theta);
        vx = 3*n*sin(theta)*x0 + cos(theta)*vx0 + 2*sin(theta)*vy0;
        vy = 6*n*(cos(theta)-1)*x0 - 2*sin(theta)*vx0 + (4*cos(theta)-3)*vy0;
        vz = -n*sin(theta)*z0 + cos(theta)*vz0;

        // Контроль: независимое двухтельное движение с теми же начальными состояниями.
        dep = ode([rDep; vDep], 0, time, 1d-11, 1d-11, gravity);
        actual = zeros(3, length(time));
        for j = 1:length(time)
            er = ref(1:3,j)/norm(ref(1:3,j));
            en = cross3(ref(1:3,j), ref(4:6,j));
            en = en/norm(en);
            et = cross3(en, er);
            actual(:,j) = [er et en]'*(dep(1:3,j)-ref(1:3,j));
        end
        difference = [x; y; z]-actual;
        error = sqrt(sum(difference.^2, "r"));
        distance = sqrt(sum(actual.^2, "r"));
        C = 2*n*x0 + vy0;
        mfprintf(fileId, "%s,%.8f,%.1f,%.9f,%.9f,%.9f,%.12f,%.12f,%.12f,%.12f,%.9f,%.9f,%.9f\n", ...
            names(element), delta, nuGridDeg(phase), x0, y0, z0, vx0, vy0, vz0, C, max(distance), max(distance)/a0, max(error));

        figure(1); clf();
        gcf().figure_size = [1100 850];
        gcf().background = color("white");
        subplot(2,2,1);
        plot(actual(1,:), actual(2,:), "b-");
        plot(x, y, "r--");
        xgrid();
        xtitle(msprintf("delta %s = %.5g %s; nu0 = %d град", names(element), delta, units(element), nuGridDeg(phase)), "x, км", "y, км");
        legend(["Кеплер" "ХКУ"]);
        subplot(2,2,2);
        plot(x, vx); xgrid();
        xtitle("Радиальный фазовый портрет ХКУ", "x, км", "vx, км/с");
        subplot(2,2,3);
        // Для нулевого поперечного движения не увеличиваем машинный шум на графике.
        if max(abs(z)) < 1d-8 & max(abs(vz)) < 1d-10 then
            plot(0, 0, "b.");
        else
            plot(z, vz);
        end
        xgrid();
        xtitle("Поперечный фазовый портрет ХКУ", "z, км", "vz, км/с");
        subplot(2,2,4);
        plot(time/period, error); xgrid();
        xtitle("Расхождение положений", "Время, витки", "Ошибка, км");
        xs2pdf(gcf(), fullfile(out, msprintf("%s_%d_nu%03d.pdf", names(element), k, nuGridDeg(phase))));
      end
    end
end
mclose(fileId);
mprintf("Готово: 4 элемента, 5 значений, 4 аномалии; результаты в %s\n", out);
