-- SM mode: one row per candidate (a set of fixed mesh settings whose P4 family is solved).
create table if not exists public.candidates (
  study_id uuid not null references public.studies(id) on delete cascade,
  idx integer not null,
  phase text not null default 'doe',
  params jsonb not null,
  status text not null default 'queued' check (status in ('queued', 'waiting_ref', 'done', 'failed')),
  score real,
  metrics jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (study_id, idx)
);
alter table public.candidates enable row level security;

drop view if exists public.sm_ranking;
create view public.sm_ranking with (security_invoker = true) as
select s.name as study, c.idx, c.phase, c.status, c.score,
       (c.params->'_mesh'->>'normal_angle_deg')::real as normal_angle_deg,
       (c.params->'_mesh'->>'local_min_size')::real * 1000 as local_min_size_mm,
       (c.params->'_mesh'->>'face_growth')::real as face_growth,
       c.params->'_mesh'->>'te_closure' as te_closure,
       (c.params->'_mesh'->>'te_ext')::real as te_ext,
       (c.params->'_mesh'->>'te_n')::real as te_n,
       (c.params->'_mesh'->>'te_asym')::real as te_asym,
       (c.params->'_mesh'->>'te_tilt')::real as te_tilt,
       (c.params->'_mesh'->>'h1')::real * 1e6 as h1_um,
       (c.params->'_mesh'->>'layers')::int as layers,
       (c.params->'_mesh'->>'inflation_growth')::real as inflation_growth,
       (c.metrics->>'selected_face_size')::real as p4_selected,
       (c.metrics->>'cells_sel')::int as cells_selected,
       (c.metrics->>'cd_sel')::real as cd_selected,
       (c.metrics->>'cl_sel')::real as cl_selected,
       (c.metrics->>'cd_err_sel_pct')::real as cd_err_pct,
       (c.metrics->>'cd_err_mean_pct')::real as cd_err_family_pct,
       (c.metrics->>'cl_err_sel_pct')::real as cl_err_pct,
       (c.metrics->>'cl_err_mean_pct')::real as cl_err_family_pct,
       (c.metrics->'ref'->>'dcd_pct')::real as ref_dcd_pct,
       (c.metrics->>'cd_nonmono')::real * 100 as cd_nonmono_pct,
       (c.metrics->>'frac_in_band_sel')::real as yplus_in_band,
       (c.metrics->>'n_converged')::int as meshes_converged,
       (c.metrics->>'pairs_pass_frac')::real as pairs_passing,
       c.params->>'confirms' as confirms,
       c.updated_at
from public.candidates c
join public.studies s on s.id = c.study_id;
