set pagination off
set confirm off
set breakpoint pending on
set auto-load off
set disable-randomization off
set debuginfod enabled off
set $permanent = 0
set $induced = 0
set $polar = 0
break LAMMPS_NS::PairAmoeba::multipole()
commands
silent
set $permanent = $permanent + 1
continue
end
break LAMMPS_NS::PairAmoeba::induce()
commands
silent
set $induced = $induced + 1
continue
end
break LAMMPS_NS::PairAmoeba::polar()
commands
silent
set $polar = $polar + 1
continue
end
run -in system.in -screen none
printf "AMOEBA calls %d %d %d\n", $permanent, $induced, $polar
