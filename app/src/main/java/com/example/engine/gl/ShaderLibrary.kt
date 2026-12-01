package com.example.engine.gl

import android.opengl.GLES30
import android.util.Log

/**
 * Core GLSL #version 300 es shader suite for TideForge Water Lab:
 * - Vivid sunlit azure sky with sculpted 2-layer cumulus & wispy cirrus clouds
 * - 4-biome crescent tropical island cove with wet sand & chromatic seafloor caustics
 * - Wind-swaying tropical coconut palm foliage shader with backlit leaf translucency
 * - 3-cascade 2D FFT Tessendorf spectral ocean (64x64 swell + 64x64 chop + dual 256x256 mipmapped
 *   capillary normal maps), GGX micro-facet sun glitter path, 32-node drifting Kelvin V-wake,
 *   3-scale cellular bubble lace, Jacobian crest whitecaps, and underwater Snell's Window
 * - Multi-material solid prop shader (patrol cruiser hull/glass, buoys, crates, coastal granite)
 */
object ShaderLibrary {
    private const val TAG = "TideForgeShaders"

    @Volatile
    var lastError: String? = null
        private set

    fun compileProgram(vertexSrc: String, fragmentSrc: String, label: String): Int {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vertexSrc, "$label.vert")
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fragmentSrc, "$label.frag")
        if (vs == 0 || fs == 0) {
            if (vs != 0) GLES30.glDeleteShader(vs)
            if (fs != 0) GLES30.glDeleteShader(fs)
            return 0
        }

        val program = GLES30.glCreateProgram()
        GLES30.glAttachShader(program, vs)
        GLES30.glAttachShader(program, fs)
        GLES30.glLinkProgram(program)

        val status = IntArray(1)
        GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetProgramInfoLog(program)
            lastError = "Link failed ($label): $log"
            Log.e(TAG, lastError!!)
            GLES30.glDeleteProgram(program)
            GLES30.glDeleteShader(vs)
            GLES30.glDeleteShader(fs)
            return 0
        }
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        return program
    }

    private fun compileShader(type: Int, src: String, label: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, src)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(shader)
            lastError = "Compile failed ($label): $log"
            Log.e(TAG, lastError!!)
            GLES30.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    fun allShaderSources(): List<Pair<String, String>> = listOf(
        "SHADOW_VERT" to SHADOW_VERT,
        "SHADOW_FOLIAGE_VERT" to SHADOW_FOLIAGE_VERT,
        "SHADOW_FRAG" to SHADOW_FRAG,
        "SKY_VERT" to SKY_VERT,
        "SKY_FRAG" to SKY_FRAG,
        "SEABED_VERT" to SEABED_VERT,
        "SEABED_FRAG" to SEABED_FRAG,
        "FOLIAGE_VERT" to FOLIAGE_VERT,
        "FOLIAGE_FRAG" to FOLIAGE_FRAG,
        "WATER_VERT" to WATER_VERT,
        "WATER_FRAG" to WATER_FRAG,
        "SOLID_VERT" to SOLID_VERT,
        "SOLID_FRAG" to SOLID_FRAG,
        "PBF_VERT" to PBF_VERT,
        "PBF_FRAG" to PBF_FRAG,
        "PARTICLE_VERT" to PARTICLE_VERT,
        "PARTICLE_FRAG" to PARTICLE_FRAG,
        "SPRAY_BILLBOARD_VERT" to SPRAY_BILLBOARD_VERT,
        "SPRAY_BILLBOARD_FRAG" to SPRAY_BILLBOARD_FRAG,
        "SPRAY_SHEET_VERT" to SPRAY_SHEET_VERT,
        "SPRAY_SHEET_FRAG" to SPRAY_SHEET_FRAG
    ) + FluidPostShaders.allShaderSources()

    // =========================================================================
    // 0. DIRECTIONAL SUN SHADOW MAP PASS SHADERS (Depth-Only 24-Bit FBO)
    // =========================================================================
    const val SHADOW_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        uniform mat4 uModel;
        uniform mat4 uLightViewProj;
        void main() {
            gl_Position = uLightViewProj * uModel * vec4(aPos, 1.0);
        }
    """

    const val SHADOW_FOLIAGE_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        uniform mat4 uModel;
        uniform mat4 uLightViewProj;
        uniform float uTime;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;
        uniform float uPhaseOffset;
        uniform float uSwayRefHeight;
        void main() {
            vec3 local = aPos;
            float refH = max(uSwayRefHeight, 0.45);
            float heightFactor = clamp(local.y / refH, 0.0, 1.35);
            float ampScale = (refH < 1.2) ? 0.42 : 1.0;
            float swayAmt = heightFactor * heightFactor * (0.08 + uWindSpeed * 0.014) * ampScale;
            float gustSpeed = (refH < 1.2) ? (2.6 + uWindSpeed * 0.14) : (1.8 + uWindSpeed * 0.08);
            float gust = sin(uTime * gustSpeed + uPhaseOffset + local.x * 0.8)
                       + 0.35 * sin(uTime * (gustSpeed * 2.1) + local.z * 1.5 + uPhaseOffset);
            vec4 world = uModel * vec4(local, 1.0);
            world.x += uWindDir.x * swayAmt * (0.55 + gust * 0.45);
            world.z += uWindDir.y * swayAmt * (0.55 + gust * 0.45);
            world.y -= abs(swayAmt * gust) * 0.12;
            gl_Position = uLightViewProj * world;
        }
    """

    const val SHADOW_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        void main() {
        }
    """

    internal const val GLSL_TONEMAP_COMMON = """
        vec3 acesToneMap(vec3 x) {
            vec3 a = x * (2.51 * x + 0.03);
            vec3 b = x * (2.43 * x + 0.59) + 0.14;
            return clamp(a / max(b, vec3(0.0001)), 0.0, 1.0);
        }
    """

    internal const val GLSL_SHADOW_COMMON = """
        uniform sampler2DShadow uShadowMap;
        uniform mat4 uLightViewProj;
        uniform float uShadowTexelSize;
        uniform int uShadowPcfTaps;
        uniform int uHasShadowMap;

        float sampleSunShadowRaw(vec3 worldPos, vec3 N, vec3 L) {
            if (uHasShadowMap == 0 || L.y < 0.03) return 1.0;
            float ndl = max(dot(N, L), 0.0);
            vec3 biasedPos = worldPos + N * (0.030 + 0.065 * (1.0 - ndl));
            vec4 lightClip = uLightViewProj * vec4(biasedPos, 1.0);
            vec3 proj = (lightClip.xyz / max(lightClip.w, 0.0001)) * 0.5 + 0.5;
            if (proj.x <= 0.002 || proj.x >= 0.998 || proj.y <= 0.002 || proj.y >= 0.998 || proj.z >= 0.999) {
                return 1.0;
            }
            float edgeX = smoothstep(0.002, 0.07, proj.x) * (1.0 - smoothstep(0.93, 0.998, proj.x));
            float edgeY = smoothstep(0.002, 0.07, proj.y) * (1.0 - smoothstep(0.93, 0.998, proj.y));
            float frustumFade = edgeX * edgeY;
            float bias = max(0.0011 * (1.0 - ndl), 0.00035);
            float refZ = proj.z - bias;

            // Per-pixel interleaved gradient noise angle rotates Poisson PCF disk for smooth penumbras
            float angle = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
            float ca = cos(angle);
            float sa = sin(angle);
            mat2 rot = mat2(ca, -sa, sa, ca);

            float vis = 0.0;
            if (uShadowPcfTaps <= 4) {
                float r = uShadowTexelSize * 1.45;
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.62, -0.32) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.72, -0.40) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.38,  0.76) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.54,  0.66) * r, refZ));
                vis *= 0.25;
            } else if (uShadowPcfTaps <= 6) {
                float r = uShadowTexelSize * 1.75;
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.28,  0.14) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.56,  0.22) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.16, -0.68) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.78,  0.34) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.74, -0.58) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.18,  0.90) * r, refZ));
                vis *= (1.0 / 6.0);
            } else {
                float r = uShadowTexelSize * 2.05;
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.22,  0.12) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.44,  0.26) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.18, -0.56) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.64,  0.22) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.62, -0.44) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.14,  0.78) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2( 0.74, -0.58) * r, refZ));
                vis += texture(uShadowMap, vec3(proj.xy + rot * vec2(-0.84,  0.38) * r, refZ));
                vis *= 0.125;
            }
            return mix(1.0, vis, frustumFade);
        }
    """

    internal const val GLSL_SKY_COMMON = VolumetricSkyAssets.GLSL_ATMOS_COMMON

    internal const val GLSL_NOISE_COMMON = """
        float hash21(vec2 p) {
            p = fract(p * vec2(123.34, 456.21));
            p += dot(p, p + 45.32);
            return fract(p.x * p.y);
        }

        // Perlin Quintic C2 value noise (eliminates Hermite C1 derivative creases)
        float valueNoise(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
            float a = hash21(i);
            float b = hash21(i + vec2(1.0, 0.0));
            float c = hash21(i + vec2(0.0, 1.0));
            float d = hash21(i + vec2(1.0, 1.0));
            return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
        }

        float fbm2(vec2 p) {
            float v = 0.0;
            float a = 0.5;
            mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
            for (int i = 0; i < 4; i++) {
                v += a * valueNoise(p);
                p = rot * p * 2.03 + vec2(13.1, 7.7);
                a *= 0.5;
            }
            return v;
        }

        // Cellular Voronoi caustic ridge web (optical focusing filaments & bright nodal vertices)
        float voronoiCausticLayer(vec2 uv, float t) {
            vec2 n = floor(uv);
            vec2 f = fract(uv);
            float d1 = 8.0;
            float d2 = 8.0;
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    vec2 g = vec2(float(i), float(j));
                    vec2 cell = n + g;
                    float hA = hash21(cell);
                    float hB = hash21(cell + vec2(31.7, 17.3));
                    vec2 o = 0.5 + 0.36 * vec2(sin(t * 0.92 + hA * 6.2831), cos(t * 0.86 + hB * 6.2831));
                    vec2 r = g + o - f;
                    float d = dot(r, r);
                    if (d < d1) {
                        d2 = d1;
                        d1 = d;
                    } else if (d < d2) {
                        d2 = d;
                    }
                }
            }
            float border = sqrt(d2) - sqrt(d1);
            return pow(clamp(1.0 - border * 1.45, 0.0001, 1.0), 4.2);
        }

        float causticPattern(vec2 uv, float t) {
            float c1 = voronoiCausticLayer(uv * 0.82 + vec2(t * 0.14, t * 0.09), t * 1.05);
            mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
            float c2 = voronoiCausticLayer((rot * uv) * 1.18 - vec2(t * 0.11, -t * 0.13), t * 1.28 + 1.7);
            return clamp(c1 * 0.72 + c2 * 0.58 + c1 * c2 * 0.55, 0.0, 1.65);
        }

        // Exact seabed bathymetry matching Kotlin WaterSurfaceField.getSeabedHeight 1:1.
        float getSeabedHeight(vec2 xz, int mode) {
            if (mode == 0) {
                return -14.5 + 1.4 * sin(xz.x * 0.08) * cos(xz.y * 0.07);
            }
            vec2 shelfD = vec2(xz.x / 76.0, (xz.y + 24.0) / 54.0);
            float reefShelf = 8.0 * exp(-dot(shelfD, shelfD));

            vec2 beachD = vec2(xz.x / 54.0, (xz.y + 26.0) / 24.0);
            float beachSlope = 3.85 * exp(-dot(beachD, beachD));

            vec2 mainD = vec2(xz.x / 36.0, (xz.y + 44.0) / 16.5);
            float mainIsland = 5.40 * exp(-dot(mainD, mainD));

            vec2 leftD = vec2((xz.x + 38.0) / 19.0, (xz.y + 17.0) / 14.0);
            float leftHeadland = 3.60 * exp(-dot(leftD, leftD));

            vec2 rightD = vec2((xz.x - 39.0) / 18.5, (xz.y + 16.0) / 14.0);
            float rightHeadland = 3.75 * exp(-dot(rightD, rightD));

            vec2 bayD = vec2(xz.x / 19.0, (xz.y + 8.0) / 10.0);
            float bayCarve = 1.15 * exp(-dot(bayD, bayD));

            vec2 barD = vec2((xz.x - 3.0) / 20.0, (xz.y - 2.5) / 7.5);
            float sandbar = 0.70 * exp(-dot(barD, barD));

            float wx = xz.x + 55.0;
            float wz = xz.y - 16.0;
            float wu = wx * 0.8988 + wz * 0.4384;
            float wv = -wx * 0.4384 + wz * 0.8988;
            float wWarp = 1.65 * sin(wu * 0.24 + 0.7) * cos(wv * 0.29 - 0.5) + 0.95 * sin(wx * 0.37 - wz * 0.31);
            vec2 wApronD = vec2((wu + wWarp * 0.55) / 21.5, (wv - wWarp * 0.45) / 14.5);
            float westApron = 5.6 * exp(-dot(wApronD, wApronD));
            vec2 wSpineD = vec2((wu - 1.2) / 13.8, (wv + 1.8 - 1.4 * sin(wu * 0.14)) / 6.2);
            float westSpine = 6.4 * exp(-dot(wSpineD, wSpineD));
            vec2 wSpurD = vec2((wu - 9.8) / 7.2, (wv - 4.2) / 5.4);
            float westSpur = 4.9 * exp(-dot(wSpurD, wSpurD));
            vec2 wPeakD = vec2((wu + 6.5) / 5.6, (wv + 2.8) / 4.8);
            float westPeak = 3.2 * exp(-dot(wPeakD, wPeakD));
            vec2 wCoveD = vec2((wu - 3.2) / 6.8, (wv + 5.6) / 4.6);
            float westCoveCarve = 3.4 * exp(-dot(wCoveD, wCoveD));
            float westIslet = westApron + westSpine + westSpur + westPeak - westCoveCarve;

            float ex = xz.x - 59.0;
            float ez = xz.y - 11.0;
            float eu = ex * 0.8480 - ez * 0.5299;
            float ev = ex * 0.5299 + ez * 0.8480;
            float eWarp = 1.55 * cos(eu * 0.23 - 0.4) * sin(ev * 0.27 + 0.8) + 0.90 * cos(ex * 0.34 + ez * 0.29);
            vec2 eApronD = vec2((eu + eWarp * 0.50) / 20.0, (ev - eWarp * 0.45) / 13.8);
            float eastApron = 5.4 * exp(-dot(eApronD, eApronD));
            vec2 eSpineD = vec2((eu + 1.5) / 13.0, (ev - 1.5 + 1.2 * cos(eu * 0.15)) / 5.8);
            float eastSpine = 5.9 * exp(-dot(eSpineD, eSpineD));
            vec2 eSpurD = vec2((eu + 9.2) / 6.8, (ev + 4.4) / 5.2);
            float eastSpur = 4.6 * exp(-dot(eSpurD, eSpurD));
            vec2 ePeakD = vec2((eu - 6.8) / 5.8, (ev - 2.4) / 4.6);
            float eastPeak = 2.9 * exp(-dot(ePeakD, ePeakD));
            vec2 eCoveD = vec2((eu + 2.6) / 6.4, (ev + 5.2) / 4.5);
            float eastCoveCarve = 3.2 * exp(-dot(eCoveD, eCoveD));
            float eastIslet = eastApron + eastSpine + eastSpur + eastPeak - eastCoveCarve;

            float duneUndul = 0.20 * sin(xz.x * 0.14 + 0.6) * cos(xz.y * 0.16 - 0.4);
            float microSand = 0.05 * sin(xz.x * 0.85 + xz.y * 0.55) * cos(xz.y * 0.7);
            return -9.6 + reefShelf + beachSlope + mainIsland + leftHeadland + rightHeadland - bayCarve + sandbar + westIslet + eastIslet + duneUndul + microSand;
        }
    """

    // =========================================================================
    // 1. FAST 2-LAYER SUNLIT CUMULUS & CIRRUS SKY SHADER (6x faster than raymarch)
    // =========================================================================
    const val SKY_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec2 aPos;
        out vec2 vNdc;
        void main() {
            vNdc = aPos;
            gl_Position = vec4(aPos, 0.9999, 1.0);
        }
    """

    val SKY_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler3D;
        in vec2 vNdc;
        out vec4 fragColor;

        uniform mat4 uInvViewProj;
        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform float uStormFactor;
        uniform float uCloudCoverage;
        uniform sampler3D uCloudVolTex;
        uniform int uCloudSteps;
        uniform int uCloudType;
        uniform float uCloudAltitude;
        uniform float uAtmosphereHaze;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON
        ${VolumetricSkyAssets.GLSL_VOLUMETRIC_CLOUDS_COMMON}

        void main() {
            vec4 farClip = uInvViewProj * vec4(vNdc, 1.0, 1.0);
            vec3 worldFar = farClip.xyz / farClip.w;
            vec3 dir = normalize(worldFar - uCamPos);
            vec3 sunDir = normalize(uSunDir);
            vec2 windDir = (length(uWindDir) > 0.001) ? normalize(uWindDir) : vec2(0.0, 1.0);

            vec3 sky = computeAtmosphereSky(dir, sunDir, uStormFactor, uAtmosphereHaze, uTime, true);

            if (dir.y > 0.002) {
                vec4 cloudRes = evalVolumetricClouds(
                    dir,
                    uCamPos.xz,
                    sunDir,
                    uCloudType,
                    uCloudCoverage,
                    uCloudAltitude,
                    uAtmosphereHaze,
                    uStormFactor,
                    windDir,
                    uWindSpeed,
                    uTime,
                    uCloudSteps,
                    gl_FragCoord.xy,
                    uCloudVolTex
                );
                sky = sky * cloudRes.a + cloudRes.rgb;
            } else {
                vec3 abyss = mix(vec3(0.004, 0.012, 0.032), vec3(0.01, 0.06, 0.15), getDayFactor(sunDir));
                float abyssMix = 1.0 - smoothstep(-0.55, -0.28, dir.y);
                sky = mix(sky, abyss, abyssMix);
            }

            fragColor = vec4(acesToneMap(sky * 1.12), 1.0);
        }
    """

    // =========================================================================
    // 2. TROPICAL ISLAND COVE & SEABED SHADER (Wet Sand + Foliage + Caustics)
    // =========================================================================
    const val SEABED_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;

        uniform mat4 uViewProj;
        out vec3 vWorldPos;
        out vec3 vNormal;

        void main() {
            vWorldPos = aPos;
            vNormal = normalize(aNormal);
            gl_Position = uViewProj * vec4(aPos, 1.0);
        }
    """

    val SEABED_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler2DShadow;
        precision highp sampler3D;
        in vec3 vWorldPos;
        in vec3 vNormal;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform float uStormFactor;
        uniform float uCausticIntensity;
        uniform float uWaterClarity;
        uniform vec4 uShadowCasters[8];
        uniform int uShadowCount;
        uniform sampler2D uNormTex0;
        uniform sampler2D uNormTex1;
        uniform sampler2D uDispTex0;
        uniform sampler2D uSwashTex;
        uniform int uHasCoastalSwash;
        uniform float uTileL0;
        uniform float uTileL1;
        uniform float uWaveHeight;
        uniform int uClipMode;        // 1 = clip submerged geometry below y = -0.08 during planar reflection pass
        uniform int uCameraUnderwater;
        uniform sampler3D uCloudVolTex;
        uniform int uCloudType;
        uniform float uCloudCoverage;
        uniform float uCloudAltitude;
        uniform float uAtmosphereHaze;
        uniform int uCloudShadowsEnabled;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;

        $GLSL_TONEMAP_COMMON
        $GLSL_SHADOW_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        // Procedural cellular beach pebbles: returns vec3(mask, toneSeed, edgeShade)
        vec3 evalBeachPebbles(vec2 xz, float scale) {
            vec2 p = xz * scale;
            vec2 n = floor(p);
            vec2 f = fract(p);
            float minDist = 8.0;
            float secondDist = 8.0;
            float cellId = 0.0;
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    vec2 g = vec2(float(i), float(j));
                    vec2 cell = n + g;
                    float hA = hash21(cell);
                    float hB = hash21(cell + vec2(37.2, 19.7));
                    vec2 o = vec2(0.18, 0.18) + vec2(hA, hB) * 0.64;
                    vec2 r = g + o - f;
                    float d = dot(r, r);
                    if (d < minDist) {
                        secondDist = minDist;
                        minDist = d;
                        cellId = hA;
                    } else if (d < secondDist) {
                        secondDist = d;
                    }
                }
            }
            float edge = sqrt(secondDist) - sqrt(minDist);
            float presence = step(0.42, hash21(n + vec2(cellId * 11.3, 5.1)));
            float pebbleMask = smoothstep(0.05, 0.17, edge) * (1.0 - smoothstep(0.16, 0.34, minDist)) * presence;
            float dome = clamp(1.0 - minDist * 2.8, 0.25, 1.0);
            return vec3(pebbleMask, cellId, dome);
        }

        void main() {
            if (uClipMode == 1 && vWorldPos.y < -0.08) discard;

            vec3 N = normalize(vNormal);
            vec3 sunDir = normalize(uSunDir);
            vec3 L = getCelestialLightDir(sunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            vec2 windDir = (length(uWindDir) > 0.001) ? normalize(uWindDir) : vec2(0.0, 1.0);

            float grain = fbm2(vWorldPos.xz * 1.15);
            float detail = valueNoise(vWorldPos.xz * 4.5);
            float microDetail = valueNoise(vWorldPos.xz * 12.5);
            float rippleSand = sin(vWorldPos.x * 2.1 + vWorldPos.z * 1.55 + grain * 2.4) * 0.5 + 0.5;
            float windDriftSand = fbm2(vWorldPos.xz * vec2(0.45, 1.15));

            // Multi-biome tropical island: wind-rippled coral sand, shingle pebble bands, volcanic basalt outcrops & lush highland grass
            vec3 warmSand = mix(vec3(0.93, 0.84, 0.65), vec3(0.80, 0.69, 0.50), grain * 0.55 + rippleSand * 0.22 + windDriftSand * 0.23);
            warmSand *= (0.94 + 0.06 * microDetail);
            float strata = sin(vWorldPos.y * 8.5 + grain * 3.8) * 0.5 + 0.5;
            vec3 basaltCliff = mix(vec3(0.18, 0.20, 0.21), vec3(0.36, 0.35, 0.32), strata * 0.65 + detail * 0.35);
            basaltCliff *= (0.78 + 0.22 * microDetail);
            vec3 duneTurf = mix(vec3(0.24, 0.44, 0.19), vec3(0.14, 0.38, 0.15), smoothstep(1.8, 3.6, vWorldPos.y));
            vec3 tropicalGrass = mix(duneTurf, vec3(0.30, 0.56, 0.21), grain * 0.65 + detail * 0.35);

            float vegMask = smoothstep(1.38, 2.38, vWorldPos.y + (grain - 0.5) * 0.52) * smoothstep(0.62, 0.86, N.y);
            float rockMask = smoothstep(0.46, 0.74, 1.0 - N.y) * smoothstep(0.35, 1.35, vWorldPos.y);

            vec3 albedo = mix(warmSand, tropicalGrass, clamp(vegMask, 0.0, 1.0));
            albedo = mix(albedo, basaltCliff, clamp(rockMask, 0.0, 1.0));

            // Scattered coastal beach pebbles & tide-line shingle clusters on gentle sand slopes
            float pebblePresence = 0.0;
            float pebbleDome = 0.0;
            if (uClipMode == 0 && vWorldPos.y > -0.65 && vWorldPos.y < 2.15 && rockMask < 0.45) {
                float shingleCluster = smoothstep(0.40, 0.72, fbm2(vWorldPos.xz * 0.55 + vec2(3.4, -1.8)));
                float bandFade = smoothstep(-0.65, -0.05, vWorldPos.y) * (1.0 - smoothstep(1.25, 2.15, vWorldPos.y));
                vec3 pMed = evalBeachPebbles(vWorldPos.xz, 3.6);
                vec3 pSmall = evalBeachPebbles(vWorldPos.xz + vec2(5.2, -3.1), 8.2);
                float pMask = max(pMed.x, pSmall.x * 0.85) * shingleCluster * bandFade * (1.0 - vegMask * 0.8);
                float pSeed = (pMed.x >= pSmall.x) ? pMed.y : pSmall.y;
                pebbleDome = (pMed.x >= pSmall.x) ? pMed.z : pSmall.z;
                vec3 pCol = mix(vec3(0.36, 0.34, 0.32), vec3(0.68, 0.61, 0.50), pSeed);
                pCol = mix(pCol, vec3(0.48, 0.38, 0.32), smoothstep(0.65, 0.92, pSeed));
                pCol *= (0.76 + 0.24 * pebbleDome);
                albedo = mix(albedo, pCol, clamp(pMask * 0.92, 0.0, 1.0));
                pebblePresence = clamp(pMask, 0.0, 1.0);
            }

            // Underwater coral reef clusters & dark seagrass beds visible through clear Snell refraction
            float depth = max(0.0, -vWorldPos.y);
            if (uClipMode == 0 && depth > 0.25) {
                float reefPatch = fbm2(vWorldPos.xz * 0.36 + vec2(4.2, -2.7));
                float coralHeads = smoothstep(0.56, 0.76, reefPatch) * smoothstep(0.32, 1.15, depth) * (1.0 - smoothstep(3.8, 6.2, depth));
                float coralVar = valueNoise(vWorldPos.xz * 3.2);
                vec3 coralCol = mix(vec3(0.58, 0.30, 0.22), vec3(0.66, 0.52, 0.24), coralVar);
                coralCol = mix(coralCol, vec3(0.26, 0.34, 0.22), smoothstep(0.62, 0.85, detail));

                float kelpPatch = fbm2(vWorldPos.xz * 0.28 - vec2(7.1, 3.4));
                float kelpMask = smoothstep(0.54, 0.74, kelpPatch) * smoothstep(0.75, 1.85, depth) * (1.0 - smoothstep(4.6, 7.5, depth));
                vec3 seagrassCol = mix(vec3(0.08, 0.24, 0.14), vec3(0.14, 0.32, 0.18), microDetail);

                albedo = mix(albedo, seagrassCol, clamp(kelpMask * 0.78, 0.0, 1.0));
                albedo = mix(albedo, coralCol, clamp(coralHeads * 0.82, 0.0, 1.0));
            }

            // Live FFT Wave-Synced Shoreline Wet Sand (advances with incoming wave crests & drains cleanly with glossy sheen)
            float sbDx = getSeabedHeight(vWorldPos.xz + vec2(0.45, 0.0), 1) - vWorldPos.y;
            float sbDz = getSeabedHeight(vWorldPos.xz + vec2(0.0, 0.45), 1) - vWorldPos.y;
            vec2 shoreOutward = normalize(-vec2(sbDx, sbDz) + vec2(1e-5, 0.0));
            float windFacing = dot(shoreOutward, -windDir);
            float windExposure = mix(0.28, 1.22, smoothstep(-0.65, 0.75, windFacing));
            vec2 bayVec = (vWorldPos.xz - vec2(0.0, -14.0)) / vec2(22.0, 14.0);
            float shelterFactor = 1.0 - exp(-dot(bayVec, bayVec)) * 0.52;
            float seaEnergy = clamp(uWaveHeight * 0.62 + uWindSpeed * 0.032 + uStormFactor * 0.45, 0.07, 1.38);
            float localSurf = clamp(seaEnergy * windExposure * shelterFactor, 0.05, 1.45);

            vec2 seaProbeA = (vWorldPos.xz + shoreOutward * 2.4) / max(uTileL0, 1.0);
            vec2 seaProbeB = (vWorldPos.xz + shoreOutward * 4.2) / max(uTileL0, 1.0);
            float fftH0 = (textureLod(uDispTex0, seaProbeA, 0.0).g * 2.0 - 1.0) * 3.2;
            float fftH1 = (textureLod(uDispTex0, seaProbeB, 0.0).g * 2.0 - 1.0) * 3.2;
            float incomingWave = max(fftH0, fftH1 * 0.85) * (0.25 + 0.75 * clamp(uWaveHeight, 0.1, 1.8));

            vec2 windFlow = windDir * (uTime * (0.14 + uWindSpeed * 0.015));
            float setGroupA = valueNoise(vWorldPos.xz * 0.12 - windFlow);
            float setGroupB = valueNoise(vWorldPos.xz * 0.27 + vec2(4.1, -2.7) - windFlow * 1.35);
            float setWarp = (setGroupA * 2.9 + setGroupB * 1.65) - 2.2;
            float setEnvelope = smoothstep(0.24, 0.76, setGroupA * 0.65 + setGroupB * 0.35);
            float surfSpeed = 1.15 + localSurf * 1.15;
            float swashSurge = sin(uTime * surfSpeed - setWarp - max(vWorldPos.y, 0.0) * 2.2) * 0.5 + 0.5;
            float swashRecede = sin(uTime * (surfSpeed * 0.78) + setWarp * 0.65 + 1.4) * 0.5 + 0.5;

            float instantRunup = max(0.06, 0.12 + localSurf * 0.34 + incomingWave * 0.44 + swashSurge * setEnvelope * (0.16 + localSurf * 0.26));
            float wetHighWater = max(instantRunup + 0.10, 0.28 + localSurf * 0.52 + max(swashSurge, swashRecede * 0.85) * 0.24);
            float wetFactor = (1.0 - smoothstep(-0.08, wetHighWater + (grain - 0.5) * 0.12, vWorldPos.y)) * (1.0 - vegMask);
            float slickFilm = (1.0 - smoothstep(-0.04, instantRunup + 0.09 + (grain - 0.5) * 0.06, vWorldPos.y)) * (1.0 - vegMask);

            // Couple real-time dynamic swash drying hysteresis & live swash sheet when inside coastal domain
            if (uHasCoastalSwash == 1) {
                vec2 swashUv = vec2((vWorldPos.x + 96.0) / 192.0, (vWorldPos.z + 80.0) / 136.0);
                if (swashUv.x > 0.01 && swashUv.x < 0.99 && swashUv.y > 0.01 && swashUv.y < 0.99) {
                    vec4 sw = texture(uSwashTex, swashUv);
                    wetFactor = clamp(max(wetFactor, sw.b * (1.0 - vegMask)), 0.0, 1.0);
                    slickFilm = clamp(max(slickFilm, smoothstep(0.04, 0.36, sw.r) * (1.0 - vegMask)), 0.0, 1.0);
                }
            }

            // Analytical micro-normal perturbation (wind-blown sand ripples, pebble dome bevels & basalt rock strata)
            float camDist = length(vWorldPos - uCamPos);
            float microBumpFade = 1.0 - smoothstep(18.0, 72.0, camDist);
            if (microBumpFade > 0.01) {
                float rPhase = vWorldPos.x * 2.1 + vWorldPos.z * 1.55 + grain * 2.4;
                vec2 sandRippleN = vec2(cos(rPhase) * 2.1, cos(rPhase) * 1.55) * 0.042 * (1.0 - vegMask) * (1.0 - rockMask) * (1.0 - slickFilm * 0.65);
                vec2 pebbleN = vec2(sin(vWorldPos.x * 18.0 + pebbleDome * 6.0), cos(vWorldPos.z * 18.0 - pebbleDome * 6.0)) * pebblePresence * 0.16;
                float rockStrataSlope = cos(vWorldPos.y * 8.5 + grain * 3.8) * 0.24 * rockMask;
                N = normalize(N + vec3(sandRippleN.x + pebbleN.x + rockStrataSlope * 0.5, 0.0, sandRippleN.y + pebbleN.y + rockStrataSlope * 0.4) * microBumpFade);
            }

            // Saturated wet sand darkens & warms subtly; slick water film enhances pebble contrast too
            vec3 wetSandTint = albedo * vec3(0.49, 0.45, 0.40);
            albedo = mix(albedo, wetSandTint, wetFactor);

            float cloudVis = sampleCloudShadow(
                vWorldPos, sunDir, uCloudType, uCloudCoverage, uCloudAltitude,
                windDir, uWindSpeed, uTime, uStormFactor, uCloudShadowsEnabled, uCloudVolTex
            );
            float sunShadowRaw = sampleSunShadowRaw(vWorldPos, N, L);
            float directSunVis = cloudVis * mix(0.24, 1.0, sunShadowRaw);
            float diff = max(dot(N, L), 0.0);
            vec3 ambient = getCelestialAmbient(sunDir, uStormFactor, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
            vec3 sunColor = getCelestialLightColor(sunDir, uStormFactor);

            vec3 color = albedo * (ambient + sunColor * diff * 0.98 * directSunVis);

            // Wet sand glossy sky & sun/moon reflection sheen + crisp dry quartz sand micro-glint
            if (vWorldPos.y > -0.08) {
                vec3 H = normalize(L + V);
                if (wetFactor > 0.02) {
                    float filmNoise = 0.85 + 0.15 * sin(vWorldPos.x * 5.0 - uTime * 2.0 + vWorldPos.z * 3.5);
                    float wetPow = mix(42.0, 118.0, clamp(slickFilm + pebblePresence * 0.35, 0.0, 1.0));
                    float wetSpec = pow(max(dot(N, H), 0.0001), wetPow) * wetFactor * (0.45 + 0.85 * slickFilm) * filmNoise * (1.0 - uStormFactor * 0.68) * cloudVis * sunShadowRaw;
                    float wetFresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.2);
                    vec3 wetSky = computeAtmosphereSky(reflect(-V, N), sunDir, uStormFactor, uAtmosphereHaze, uTime, false);
                    color = mix(color, wetSky * 0.88, slickFilm * wetFresnel * 0.52 * (1.0 - uStormFactor * 0.45));
                    color += sunColor * wetSpec * 0.72;
                }
                if (vegMask < 0.3 && wetFactor < 0.4) {
                    float quartzSparkle = pow(valueNoise(vWorldPos.xz * 26.0), 7.0) * (1.0 - vegMask) * (1.0 - wetFactor);
                    color += sunColor * quartzSparkle * diff * cloudVis * sunShadowRaw * 0.22;
                }
            }

            // Underwater live 2-cascade FFT-warped cellular Voronoi chromatic caustics + directional sun shadow occlusion
            if (uClipMode == 0 && depth > 0.01) {
                float hullShadow = 1.0;
                for (int i = 0; i < 8; i++) {
                    if (i >= uShadowCount) break;
                    vec4 sc = uShadowCasters[i];
                    vec2 projected = sc.xy - L.xz * (depth / max(L.y, 0.25));
                    float d = length(vWorldPos.xz - projected);
                    float occ = smoothstep(sc.z * 0.35, sc.z * 1.35, d);
                    hullShadow = min(hullShadow, mix(0.26, 1.0, occ));
                }
                float totalUnderShadow = min(hullShadow, mix(0.12, 1.0, sunShadowRaw));

                // Warp Voronoi seafloor caustics with BOTH Cascade 0 swell & Cascade 1 mid-chop normals
                vec4 surfN0 = texture(uNormTex0, vWorldPos.xz / max(uTileL0, 1.0));
                vec4 surfN1 = texture(uNormTex1, vWorldPos.xz / max(uTileL1, 1.0));
                vec2 surfSlope = (surfN0.rg * 2.0 - 1.0) * 1.45 + (surfN1.rg * 2.0 - 1.0) * 0.55;
                vec2 caustUv = vWorldPos.xz * 0.58 + L.xz * depth * 0.26 + surfSlope * clamp(depth * 0.24, 0.04, 1.15);

                // Dual-scale RGB chromatic dispersion Voronoi caustics (sharp emerald/cyan/gold prism edges)
                vec2 dispOff = vec2(0.040, 0.020) * (1.0 + depth * 0.09);
                float cR = causticPattern(caustUv + dispOff, uTime * 1.05);
                float cG = causticPattern(caustUv, uTime * 1.05);
                float cB = causticPattern(caustUv - dispOff, uTime * 1.05);
                float cFine = causticPattern(caustUv * 1.85 - surfSlope * 0.25, uTime * 1.25) * (1.0 - smoothstep(0.3, 5.5, depth));
                vec3 caustics = vec3(cR, cG, cB) + vec3(0.85, 0.96, 1.05) * cFine * 0.36;

                float depthFade = exp(-depth * (0.19 / max(uWaterClarity, 0.2)));
                float shallowBoost = smoothstep(0.02, 0.24, depth);
                color += caustics * sunColor * uCausticIntensity * depthFade * shallowBoost * totalUnderShadow * cloudVis * 0.96;
                color *= mix(0.54, 1.0, hullShadow);
            }

            // Cohesive fog: Beer-Lambert exponential underwater depth fog when submerged, else horizon sky fog
            float dayF = getDayFactor(sunDir);
            float seabedExp = 1.15;
            if (uCameraUnderwater == 1) {
                float uFog = 1.0 - exp(-camDist * (0.072 / max(uWaterClarity, 0.24)));
                vec3 underFogCol = mix(vec3(0.008, 0.14, 0.26), vec3(0.015, 0.28, 0.38), clamp(uWaterClarity * 0.85, 0.0, 1.0)) * mix(0.24, 1.0, dayF);
                color = mix(color, underFogCol, clamp(uFog, 0.0, 0.95));
            } else {
                vec3 viewToPixel = normalize(vWorldPos - uCamPos);
                vec3 horizDir = normalize(vec3(viewToPixel.x, max(viewToPixel.y, 0.0002), viewToPixel.z));
                float altFogLift = max(uCamPos.y - 18.0, 0.0) * 1.35;
                float fogDist = max(camDist - (40.0 + altFogLift), 0.0);
                float fogRate = mix(0.0040, 0.0058, clamp(uAtmosphereHaze, 0.0, 1.0)) * (1.0 + uStormFactor * 0.22);
                float fogAmt = clamp(1.0 - exp(-pow(fogDist * fogRate, 1.80)), 0.0, 1.0);
                vec3 skyHorizon = computeAtmosphereSky(horizDir, sunDir, uStormFactor, uAtmosphereHaze, uTime, false);
                color = mix(color, skyHorizon, fogAmt);
                seabedExp = mix(1.15, 1.12, fogAmt);
            }

            fragColor = vec4(acesToneMap(color * seabedExp), 1.0);
        }
    """

    // =========================================================================
    // 2B. WIND-SWAYING TROPICAL COCONUT PALM & DUNE GRASS FOLIAGE SHADER
    // =========================================================================
    const val FOLIAGE_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;

        uniform mat4 uModel;
        uniform mat4 uViewProj;
        uniform float uTime;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;
        uniform float uPhaseOffset;
        uniform float uSwayRefHeight;

        out vec3 vWorldPos;
        out vec3 vNormal;
        out float vHeight;

        void main() {
            vec3 local = aPos;
            float refH = max(uSwayRefHeight, 0.45);
            float heightFactor = clamp(local.y / refH, 0.0, 1.35);
            float ampScale = (refH < 1.2) ? 0.42 : 1.0;
            float swayAmt = heightFactor * heightFactor * (0.08 + uWindSpeed * 0.014) * ampScale;
            float gustSpeed = (refH < 1.2) ? (2.6 + uWindSpeed * 0.14) : (1.8 + uWindSpeed * 0.08);
            float gust = sin(uTime * gustSpeed + uPhaseOffset + local.x * 0.8)
                       + 0.35 * sin(uTime * (gustSpeed * 2.1) + local.z * 1.5 + uPhaseOffset);
            vec4 world = uModel * vec4(local, 1.0);
            world.x += uWindDir.x * swayAmt * (0.55 + gust * 0.45);
            world.z += uWindDir.y * swayAmt * (0.55 + gust * 0.45);
            world.y -= abs(swayAmt * gust) * 0.12;

            vWorldPos = world.xyz;
            vNormal = normalize(mat3(uModel) * aNormal);
            vHeight = local.y;
            gl_Position = uViewProj * world;
        }
    """

    val FOLIAGE_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler2DShadow;
        precision highp sampler3D;
        in vec3 vWorldPos;
        in vec3 vNormal;
        in float vHeight;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform vec3 uBaseColor;
        uniform vec3 uTipColor;
        uniform int uIsFrond; // 0 = palm trunk, 1 = palm fronds, 2 = coastal dune grass
        uniform float uStormFactor;
        uniform int uClipMode;
        uniform float uTime;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;
        uniform sampler3D uCloudVolTex;
        uniform int uCloudType;
        uniform float uCloudCoverage;
        uniform float uCloudAltitude;
        uniform float uAtmosphereHaze;
        uniform int uCloudShadowsEnabled;

        $GLSL_TONEMAP_COMMON
        $GLSL_SHADOW_COMMON
        $GLSL_SKY_COMMON

        void main() {
            if (uClipMode == 1 && vWorldPos.y < -0.08) discard;

            vec3 N = normalize(vNormal);
            if (!gl_FrontFacing) N = -N;
            vec3 sunDir = normalize(uSunDir);
            vec3 L = getCelestialLightDir(sunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            vec2 windDir = (length(uWindDir) > 0.001) ? normalize(uWindDir) : vec2(0.0, 1.0);

            float grad;
            if (uIsFrond == 1) {
                grad = clamp((vHeight - 2.3) / 2.6, 0.0, 1.0);
            } else if (uIsFrond == 2) {
                grad = clamp(vHeight / 0.72, 0.0, 1.0);
            } else {
                grad = clamp(vHeight / 4.5, 0.0, 1.0);
            }
            vec3 albedo = mix(uBaseColor, uTipColor, grad);
            if (uIsFrond == 0) {
                float ring = 0.86 + 0.14 * sin(vHeight * 14.0);
                albedo *= ring;
            }

            float cloudVis = sampleCloudShadow(
                vWorldPos, sunDir, uCloudType, uCloudCoverage, uCloudAltitude,
                windDir, uWindSpeed, uTime, uStormFactor, uCloudShadowsEnabled, uCloudVolTex
            );
            float sunShadowVis = mix(0.32, 1.0, sampleSunShadowRaw(vWorldPos, N, L));
            float sunsetTint = (1.0 - smoothstep(0.06, 0.34, clamp(sunDir.y, -0.2, 1.0))) * (1.0 - uStormFactor * 0.75);
            float diff = max(dot(N, L), 0.0);
            vec3 ambient = getCelestialAmbient(sunDir, uStormFactor, 0.65);
            vec3 sunCol = getCelestialLightColor(sunDir, uStormFactor);
            vec3 col = albedo * (ambient + sunCol * diff * 0.96 * cloudVis * sunShadowVis);

            // Backlit leaf subsurface translucency on palm fronds & coastal grass blades
            if (uIsFrond >= 1) {
                float backlit = pow(clamp(dot(V, -L), 0.0001, 1.0), 2.6);
                vec3 leafSss = (uIsFrond == 2)
                    ? mix(vec3(0.36, 0.56, 0.18), vec3(0.84, 0.62, 0.22), sunsetTint)
                    : mix(vec3(0.28, 0.68, 0.16), vec3(0.86, 0.58, 0.16), sunsetTint);
                leafSss *= mix(0.18, 1.0, getDayFactor(sunDir));
                float sssStrength = (uIsFrond == 2) ? 0.34 : 0.56;
                col += leafSss * backlit * (1.0 - uStormFactor * 0.6) * cloudVis * sunShadowVis * sssStrength;
            }

            float camDist = length(vWorldPos - uCamPos);
            vec3 viewToPixel = normalize(vWorldPos - uCamPos);
            vec3 horizDir = normalize(vec3(viewToPixel.x, max(viewToPixel.y, 0.0002), viewToPixel.z));
            float altFogLift = max(uCamPos.y - 18.0, 0.0) * 1.35;
            float fogDist = max(camDist - (40.0 + altFogLift), 0.0);
            float fogRate = mix(0.0040, 0.0058, clamp(uAtmosphereHaze, 0.0, 1.0)) * (1.0 + uStormFactor * 0.22);
            float fogAmt = clamp(1.0 - exp(-pow(fogDist * fogRate, 1.80)), 0.0, 1.0);
            vec3 skyHorizon = computeAtmosphereSky(horizDir, sunDir, uStormFactor, uAtmosphereHaze, uTime, false);
            col = mix(col, skyHorizon, fogAmt);

            fragColor = vec4(acesToneMap(col * mix(1.15, 1.12, fogAmt)), 1.0);
        }
    """

    // =========================================================================
    // 3. MULTI-CASCADE 2D FFT OCEAN SHADER (Water Pro Architecture)
    //    - Vertex: Nyquist-clean Cascade 0 FFT displacement (48m..6m) + gentle near-field
    //      Cascade 1 lift with smooth coastal shoaling (zero spiky foreground triangles)
    //    - Fragment: 3-cascade mipmapped 2D FFT normals (73,728+ physical frequencies),
    //      physically-based GGX micro-facet sun glitter path, Jacobian crest whitecaps,
    //      32-node drifting Kelvin V-wake, 3-scale cellular bubble lace, deep cobalt
    //      opaque open sea, translucent turquoise cove, and Underwater Snell's Window!
    // =========================================================================
    val WATER_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec4 aClip;
        layout(location = 1) in float aMorph;

        uniform mat4 uViewProj;
        uniform mat4 uReflViewProj;
        uniform float uTime;
        uniform int uMode;
        uniform vec3 uTileLengths; // (L0, L1, L2) in meters
        uniform float uTileMacro;  // Cascade M macro deep-ocean swell tile length (meters)
        uniform vec2 uClipOrigin;
        uniform vec2 uFarFade;
        uniform sampler2D uDispTex0;      // RGBA: Dx, H, Dz, Fold (Cascade 0)
        uniform sampler2D uNormTex1;      // RGBA: Sx, Sz, Fold, H (Cascade 1)
        uniform sampler2D uMacroDispTex;  // RGBA: H, Sx, Sz, SlopeMag (Cascade M 4th swell band)
        uniform sampler2D uCoastalTex;    // RGBA: SDF, refrDirX, refrDirZ, shelter
        uniform sampler2D uSwashTex;      // RGBA: swashElev, swashFoam, wetSand, breakerBore
        uniform int uHasCoastalSwash;
        uniform sampler2D uGpuHeightTex;  // RGBA16F: R cascade0 height, G cascade1 height
        uniform int uUseGpuHeight;
        uniform sampler2D uWakeTex;
        uniform vec2 uWakeOrigin;
        uniform float uWakeWorldSize;
        uniform int uUseWorldFields;

        out vec3 vWorldPos;
        out vec2 vBaseXZ;
        out float vDepth;
        out float vWaveElev;
        out float vShoalAtten;
        out float vFarFade;
        out vec4 vReflClip;

        $GLSL_NOISE_COMMON

        void main() {
            vec2 local = mix(aClip.xy, aClip.zw, clamp(aMorph, 0.0, 1.0));
            vec2 baseXZ = local + uClipOrigin;
            float seabed = getSeabedHeight(baseXZ, uMode);
            float stillDepth = max(0.0, -seabed);

            // Smooth coastal shoaling dampens open-sea swells cleanly toward the beach without folding clipmap quads
            float shoalAtten = (uMode == 1) ? (0.06 + 0.94 * smoothstep(0.0, 2.8, stillDepth)) : 1.0;
            float farFade = 1.0 - smoothstep(uFarFade.x, max(uFarFade.y, uFarFade.x + 1.0), length(local));
            float nearMidFade = 1.0 - smoothstep(14.0, 44.0, length(local));

            // Cascade 0 smooth rolling ocean swell displacement (wavelengths 48m..6m)
            vec2 uv0 = baseXZ / uTileLengths.x;
            vec4 d0 = textureLod(uDispTex0, uv0, 0.0);
            float dx0 = (d0.r * 2.0 - 1.0) * 3.2;
            float h0 = (d0.g * 2.0 - 1.0) * 3.2;
            float dz0 = (d0.b * 2.0 - 1.0) * 3.2;

            // Cascade M (4th macro deep-ocean swell band) eliminates high-altitude aerial tiling
            vec2 uvM = baseXZ / max(uTileMacro, 48.0);
            float hM = (textureLod(uMacroDispTex, uvM, 0.0).r * 2.0 - 1.0) * 2.4;

            vec2 uv1 = baseXZ / uTileLengths.y;
            float h1Raw = (textureLod(uNormTex1, uv1, 0.0).a * 2.0 - 1.0) * 1.4;
            float h1 = h1Raw * nearMidFade * shoalAtten * 0.42;
            if (uUseGpuHeight == 1) {
                h0 = textureLod(uGpuHeightTex, uv0, 0.0).r;
                h1 = textureLod(uGpuHeightTex, uv1, 0.0).g * nearMidFade * shoalAtten * 0.42;
            }

            // Subtract soft-clamped Tessendorf horizontal chop so wave crests pinch smoothly without self-folding
            float swellScale = shoalAtten * farFade;
            float horizScale = (uMode == 1) ? (swellScale * smoothstep(0.0, 2.0, stillDepth)) : swellScale;
            vec2 rawChop = vec2(dx0, dz0) * horizScale;
            float chopLen = length(rawChop);
            float maxSafeChop = 1.15;
            vec2 safeChop = (chopLen > 0.0001) ? rawChop * (maxSafeChop / (maxSafeChop + chopLen)) : vec2(0.0);
            vec3 pos;
            pos.x = baseXZ.x - safeChop.x;
            pos.z = baseXZ.y - safeChop.y;
            pos.y = (h0 + hM * 0.36) * swellScale + h1;

            // Hybrid SDF-Refracted Peeling Shore Breakers & Thin Foreshore Swash Sheet
            if (uMode == 1 && uHasCoastalSwash == 1) {
                vec2 coastalUv = vec2((baseXZ.x + 96.0) / 192.0, (baseXZ.y + 80.0) / 136.0);
                if (coastalUv.x > 0.01 && coastalUv.x < 0.99 && coastalUv.y > 0.01 && coastalUv.y < 0.99) {
                    vec4 sw = textureLod(uSwashTex, coastalUv, 0.0);
                    float boreLift = sw.a * 0.28 * farFade;
                    float swashLift = sw.r * 0.38 * farFade * (1.0 - smoothstep(0.6, 3.2, stillDepth));
                    pos.y += boreLift + swashLift;
                }
            } else if (uMode == 1 && stillDepth > 0.15 && stillDepth < 3.4) {
                float shoalBand = smoothstep(0.15, 0.85, stillDepth) * (1.0 - smoothstep(1.45, 3.4, stillDepth));
                float gentlePhase = stillDepth * 2.45 - uTime * 1.95;
                pos.y += sin(gentlePhase) * 0.09 * shoalBand;
            }

            // Physical 3D hull-slicing wake displacement (bow pressure mound, hull displacement trough & spreading Kelvin waves!)
            if (uUseWorldFields == 1) {
                vec2 wakeUv = (pos.xz - uWakeOrigin) / max(uWakeWorldSize, 1.0);
                if (wakeUv.x > 0.015 && wakeUv.x < 0.985 && wakeUv.y > 0.015 && wakeUv.y < 0.985) {
                    float edgeX = smoothstep(0.015, 0.08, wakeUv.x) * (1.0 - smoothstep(0.92, 0.985, wakeUv.x));
                    float edgeY = smoothstep(0.015, 0.08, wakeUv.y) * (1.0 - smoothstep(0.92, 0.985, wakeUv.y));
                    float wakeH = (textureLod(uWakeTex, wakeUv, 0.0).r - 0.5) * 2.0;
                    pos.y += wakeH * edgeX * edgeY * shoalAtten * farFade;
                }
            }

            float dynamicDepth = pos.y - seabed;

            vWorldPos = pos;
            vBaseXZ = baseXZ;
            vDepth = dynamicDepth;
            vWaveElev = pos.y;
            vShoalAtten = shoalAtten;
            vFarFade = farFade;
            vReflClip = uReflViewProj * vec4(pos.x, 0.0, pos.z, 1.0);

            gl_Position = uViewProj * vec4(pos, 1.0);
        }
    """

    val WATER_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler2DShadow;
        precision highp sampler3D;
        in vec3 vWorldPos;
        in vec2 vBaseXZ;
        in float vDepth;
        in float vWaveElev;
        in float vShoalAtten;
        in float vFarFade;
        in vec4 vReflClip;

        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uTime;
        uniform int uMode;
        uniform vec3 uTileLengths; // (L0=48.0, L1=13.7, L2=3.1)
        uniform float uStormFactor;
        uniform float uCloudCoverage;
        uniform float uFresnelStrength;
        uniform float uFoamThreshold;
        uniform float uSubsurfaceIntensity;
        uniform float uCausticIntensity;
        uniform float uWaterClarity;
        uniform float uSurfaceDetail;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;
        uniform float uWaveHeight;
        uniform float uRainIntensity;
        uniform vec4 uRipples[24];
        uniform vec4 uWakePoints[56];
        uniform vec4 uWakeDirs[56];
        uniform sampler2D uFoamTex;
        uniform sampler2D uWakeTex;
        uniform vec2 uFoamOrigin;
        uniform vec2 uWakeOrigin;
        uniform float uFoamWorldSize;
        uniform float uWakeWorldSize;
        uniform float uWakeInvRes;
        uniform int uUseWorldFields;
        uniform int uColorMode;
        uniform vec3 uJerlovAbsorb;
        uniform int uSsrSteps;
        uniform mat4 uViewProj;

        uniform sampler2D uNormTex0;      // 64x64 mipmapped Cascade 0 slopes + temporal persistent foam
        uniform sampler2D uNormTex1;      // 64x64 mipmapped Cascade 1 mid-chop slopes + temporal foam
        uniform sampler2D uMicroTexA;     // 256x256 mipmapped 65,536-freq capillary normal + ridge A
        uniform sampler2D uMicroTexB;     // 256x256 mipmapped 65,536-freq capillary normal + ridge B
        uniform sampler2D uMacroDispTex;  // 64x64 4th macro swell band (H, Sx, Sz, slopeMag)
        uniform float uTileMacro;
        uniform sampler2D uCoastalTex;    // 256x256 baked coastal SDF, refracted surf dir, bay shelter
        uniform sampler2D uSwashTex;      // 128x128 dynamic swash sheet, swash foam, wet sand, breaker bore
        uniform int uHasCoastalSwash;

        // Water Pro v4.5 Screen-Space Refraction, 24-Bit Depth & Real-Time Planar Reflections
        uniform sampler2D uSceneColorTex;
        uniform sampler2D uSceneDepthTex;
        uniform int uHasSceneRefraction;
        uniform sampler2D uReflTex;
        uniform int uHasPlanarRefl;
        uniform vec2 uInvViewport;
        uniform vec2 uNearFar;
        uniform sampler3D uCloudVolTex;
        uniform int uCloudType;
        uniform float uCloudAltitude;
        uniform float uAtmosphereHaze;
        uniform int uCloudShadowsEnabled;

        $GLSL_TONEMAP_COMMON
        $GLSL_SHADOW_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        float linearizeDepth(float d, float nearP, float farP) {
            return (nearP * farP) / max(farP - d * (farP - nearP), 0.0001);
        }

        // Synced atmospheric sky + 3D noise cloud reflection fallback for WATER_FRAG & Snell's window
        vec3 computeSkyWithClouds(vec3 worldOrigin, vec3 dir, vec3 sunDir, float stormFactor, float cover, float t, bool includeCelestials) {
            vec3 sky = computeAtmosphereSky(dir, sunDir, stormFactor, uAtmosphereHaze, t, includeCelestials);
            if (uCloudType == 5 || dir.y <= 0.02) return sky;

            float effCover = clamp(mix(cover, 0.88, stormFactor * 0.65), 0.0, 0.98);
            if (uCloudType == 2) effCover = max(effCover, 0.64);
            if (uCloudType == 4) effCover = max(effCover, 0.56);
            if (effCover <= 0.04) return sky;

            float cloudBaseY = mix(680.0, 1550.0, uCloudAltitude);
            if (uCloudType == 3) cloudBaseY += 950.0;
            vec2 hitXZ = worldOrigin.xz + dir.xz * ((cloudBaseY - worldOrigin.y) / max(dir.y, 0.06));
            vec2 windDir = (length(uWindDir) > 0.001) ? normalize(uWindDir) : vec2(0.0, 1.0);
            vec2 advect = windDir * (t * (0.008 + uWindSpeed * 0.0018));
            vec2 uv = hitXZ / CLOUD_WORLD_SCALE + advect;

            float n;
            if (uCloudType == 3) {
                vec2 windPerp = vec2(-windDir.y, windDir.x);
                vec2 shearUv = vec2(dot(uv, windDir) * 0.65, dot(uv, windPerp) * 2.10);
                n = textureLod(uCloudVolTex, vec3(shearUv * 1.45, 0.45), 0.0).a;
            } else {
                n = textureLod(uCloudVolTex, vec3(uv, 0.25 + uCloudAltitude * 0.35), 0.0).r;
            }
            float thresh = clamp(0.70 - effCover * 0.44, 0.14, 0.82);
            if (uCloudType == 3) thresh += 0.08;
            float mask = smoothstep(thresh, thresh + 0.26, n) * smoothstep(0.02, 0.22, dir.y);

            float sunsetWarm = (1.0 - smoothstep(0.04, 0.34, clamp(sunDir.y, -0.2, 1.0))) * (1.0 - stormFactor * 0.75);
            float nightF = getNightFactor(sunDir);
            vec3 cloudLit = mix(vec3(0.98, 0.98, 0.97), vec3(0.98, 0.66, 0.40), sunsetWarm * 0.8);
            cloudLit = mix(cloudLit, vec3(0.24, 0.32, 0.46), nightF);
            cloudLit = mix(cloudLit, vec3(0.28, 0.33, 0.40), stormFactor * 0.82);
            float alphaWeight = (uCloudType == 3) ? 0.34 : 0.72;
            return mix(sky, cloudLit, mask * alphaWeight);
        }

        // Infinite-resolution 3-scale cellular bubble lace (zero pixel blocks at any zoom)
        float computeCellularBubbleLace(vec2 xz, vec2 flow1, vec2 flow2, float fineFade) {
            float macro = valueNoise(xz * 1.75 - flow1 * 0.68);
            float webA = 1.0 - abs(valueNoise(xz * 5.8 - flow1 * 0.98) * 2.0 - 1.0);
            float webB = 1.0 - abs(valueNoise(xz * 12.8 + flow2 * 1.25 + vec2(4.7, 2.3)) * 2.0 - 1.0);
            float web = pow(clamp(webA * 0.60 + webB * 0.40, 0.0001, 1.0), 1.90);
            float bubbles = valueNoise(xz * 24.0 - flow1 * 1.35 + flow2 * 0.75) * fineFade + 0.45 * (1.0 - fineFade);
            return clamp(macro * 0.28 + web * 0.50 + bubbles * 0.22, 0.0, 1.0);
        }

        // Physically-based GGX (Trowbridge-Reitz) micro-facet specular distribution
        float distributionGGX(float NdotH, float alpha) {
            float a2 = alpha * alpha;
            float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
            return a2 / max(3.14159265 * denom * denom, 0.00008);
        }

        // Fast 2D hash for procedural multi-layer capillary raindrop ripples
        vec3 rainHash32(vec2 p) {
            vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
            p3 += dot(p3, p3.yxz + 33.33);
            return fract((p3.xxy + p3.yzz) * p3.zyx);
        }

        // Single hashed-grid octave of tiny, short-lived, foam-free capillary raindrop rings
        vec2 evalRainOctave(vec2 xz, float cellSize, float t, float speedScale) {
            vec2 gv = xz / cellSize;
            vec2 id = floor(gv);
            vec2 f = fract(gv);
            vec3 h = rainHash32(id);
            float cycleLen = 0.52 + h.z * 0.34;
            float phase = fract(t * speedScale / cycleLen + h.z);
            // Randomize drop center per cycle so consecutive drops never strike the exact same spot
            float cycleId = floor(t * speedScale / cycleLen + h.z);
            vec3 h2 = rainHash32(id + vec2(cycleId * 17.3, cycleId * 31.7));
            vec2 dropCenter = vec2(0.18, 0.18) + h2.xy * 0.64;
            vec2 diff = (f - dropCenter) * cellSize;
            float dist = length(diff);
            float maxRad = cellSize * 0.40;
            if (dist > maxRad || dist < 0.003) return vec2(0.0);

            float waveFront = phase * maxRad;
            float d = dist - waveFront;
            float env = exp(-d * d * 58.0) * pow(1.0 - phase, 1.65) * smoothstep(0.0, 0.07, phase);
            float slopeMag = env * sin(d * 38.0) * 0.24;
            return (diff / dist) * slopeMag;
        }

        vec2 computeCapillaryRainSlope(vec2 xz, float t, float intensity, float distFade) {
            if (intensity <= 0.01 || distFade <= 0.01) return vec2(0.0);
            float spd = 0.85 + intensity * 0.45;
            vec2 s = evalRainOctave(xz, 1.45, t, spd);
            s += evalRainOctave(xz + vec2(3.7, 5.1), 2.05, t + 0.31, spd * 0.92) * 0.85;
            if (intensity > 0.35) {
                s += evalRainOctave(xz - vec2(6.3, 2.9), 1.08, t + 0.67, spd * 1.12) * 0.72 * smoothstep(0.35, 0.85, intensity);
            }
            return s * clamp(intensity, 0.0, 1.0) * distFade;
        }

        void main() {
            // Pixel-exact coastal shoreline depth eliminates coarse 2.2m clipmap sawtooth edges
            float pixelDepth = vDepth;
            float pixelSeabed = -14.5;
            if (uMode == 1) {
                pixelSeabed = getSeabedHeight(vWorldPos.xz, uMode);
                pixelDepth = vWaveElev - pixelSeabed;
                if (pixelDepth < -0.04) discard;
            }

            vec3 sunDir = normalize(uSunDir);
            vec3 L = getCelestialLightDir(sunDir);
            float dayF = getDayFactor(sunDir);
            float cloudVis = sampleCloudShadow(
                vWorldPos, sunDir, uCloudType, uCloudCoverage, uCloudAltitude,
                uWindDir, uWindSpeed, uTime, uStormFactor, uCloudShadowsEnabled, uCloudVolTex
            );
            vec3 V = normalize(uCamPos - vWorldPos);
            float camDist = length(vWorldPos - uCamPos);
            float midFade = 1.0 - smoothstep(34.0, 136.0, camDist);
            float microFade = 1.0 - smoothstep(18.0, 92.0, camDist);
            float fineFade = 1.0 - smoothstep(10.0, 52.0, camDist);

            // 1. MULTI-CASCADE (4-BAND) JONSWAP 2D FFT NORMALS & HORIZON ANTI-TILING (Mipmapped!)
            float farSlopeFloor = mix(0.32, 1.0, vFarFade);
            vec4 n0 = texture(uNormTex0, vBaseXZ / uTileLengths.x);
            vec2 slope0 = (n0.rg * 2.0 - 1.0) * 1.95 * vShoalAtten * farSlopeFloor;
            float fold0 = n0.b * vShoalAtten * vFarFade;

            // Cascade M (4th macro swell band) keeps long non-repeating swells crisp even from 160m Sky Fly altitude
            vec4 nM = texture(uMacroDispTex, vBaseXZ / max(uTileMacro, 48.0));
            vec2 slopeM = (nM.gb * 2.0 - 1.0) * 1.40 * 0.36 * vShoalAtten;
            slope0 += slopeM;

            // Golden-ratio 37-degree rotated distant swell octave breaks open-ocean periodicity near horizon
            float farTileMix = smoothstep(24.0, 88.0, camDist);
            if (farTileMix > 0.01) {
                mat2 rotFar = mat2(0.7986, -0.6018, 0.6018, 0.7986);
                vec2 farUv = (rotFar * vBaseXZ) / (uTileLengths.x * 1.618);
                vec4 n0Far = texture(uNormTex0, farUv);
                vec2 farSlopeRaw = (n0Far.rg * 2.0 - 1.0) * 1.85;
                vec2 farSlopeWorld = vec2(
                    farSlopeRaw.x * 0.7986 + farSlopeRaw.y * 0.6018,
                    -farSlopeRaw.x * 0.6018 + farSlopeRaw.y * 0.7986
                ) * vShoalAtten * farSlopeFloor;
                slope0 = mix(slope0, (slope0 * 0.56 + farSlopeWorld * 0.60), farTileMix * 0.72);
                fold0 = mix(fold0, max(fold0, n0Far.b * vShoalAtten * vFarFade * 0.85), farTileMix * 0.55);
            }

            // Storm-bounded Cascade 1 mid-chop slopes keep swells glossy & liquid even at 25 m/s
            vec4 n1 = texture(uNormTex1, vWorldPos.xz / uTileLengths.y);
            float chopDamp = 1.0 / (1.0 + uStormFactor * 0.28);
            vec2 slope1 = (n1.rg * 2.0 - 1.0) * (1.92 * chopDamp) * (0.28 + 0.72 * vShoalAtten) * midFade;
            float fold1 = n1.b * vShoalAtten * midFade;

            // Cascade 2: Live Surface-Detail-scaled glossy capillary ripples (capped in storms)
            float detailScale = 0.14 + uSurfaceDetail * 0.92;
            float windCap = 0.56 + clamp(uWindSpeed / 22.0, 0.0, 0.54);
            vec2 windDriftA = uWindDir * (uTime * (0.13 + uWindSpeed * 0.011));
            vec2 perpWind = vec2(-uWindDir.y, uWindDir.x);
            vec2 windDriftB = (uWindDir * 0.74 + perpWind * 0.67) * (uTime * (0.18 + uWindSpeed * 0.014));

            vec2 microUvA = vWorldPos.xz / uTileLengths.z - windDriftA;
            mat2 rotMicro = mat2(0.82, -0.57, 0.57, 0.82);
            vec2 microUvB = (rotMicro * vWorldPos.xz) / (uTileLengths.z * 0.29) - windDriftB;

            vec4 mA = texture(uMicroTexA, microUvA);
            vec4 mB = texture(uMicroTexB, microUvB);
            vec2 slopeMicroA = (mA.rg * 2.0 - 1.0) * 1.65;
            vec2 slopeMicroB = (mB.rg * 2.0 - 1.0) * 1.65;
            vec2 slopeMicroBWorld = vec2(
                slopeMicroB.x * 0.82 + slopeMicroB.y * 0.57,
                -slopeMicroB.x * 0.57 + slopeMicroB.y * 0.82
            );
            vec2 microSlope = (slopeMicroA * 0.34 * microFade + slopeMicroBWorld * 0.19 * fineFade) * windCap * detailScale;

            // 2. Hybrid Path-Aligned Symmetric Kelvin V-Wake + Subtle Dispersive Ripple Slopes
            vec2 wakeSlope = vec2(0.0);
            float propWashFoam = 0.0;
            float kelvinCrestFoam = 0.0;
            if (uUseWorldFields == 1) {
                vec2 wakeUv = (vWorldPos.xz - uWakeOrigin) / max(uWakeWorldSize, 1.0);
                if (wakeUv.x > 0.02 && wakeUv.x < 0.98 && wakeUv.y > 0.02 && wakeUv.y < 0.98) {
                    float texel = max(uWakeInvRes, 1.0 / 256.0);
                    float hC  = (texture(uWakeTex, wakeUv).r - 0.5) * 2.0;
                    float hXp = (texture(uWakeTex, wakeUv + vec2(texel, 0.0)).r - 0.5) * 2.0;
                    float hXm = (texture(uWakeTex, wakeUv - vec2(texel, 0.0)).r - 0.5) * 2.0;
                    float hZp = (texture(uWakeTex, wakeUv + vec2(0.0, texel)).r - 0.5) * 2.0;
                    float hZm = (texture(uWakeTex, wakeUv - vec2(0.0, texel)).r - 0.5) * 2.0;
                    float metersPerTexel = max(uWakeWorldSize * texel, 0.05);
                    // Physical 3D dispersive wake wave normals + surging bow/Kelvin crest foam
                    vec2 wGrad = vec2(hXp - hXm, hZp - hZm) / (2.0 * metersPerTexel);
                    wakeSlope += wGrad * 1.45;
                    float gradMag = length(wGrad);
                    propWashFoam = max(propWashFoam, max(hC, 0.0) * 0.24 + smoothstep(0.16, 0.62, gradMag) * max(hC, 0.0) * 0.44);
                }
            }
            float seaDisperse = clamp(max(uWindSpeed - 2.2, 0.0) * 0.048 + uWaveHeight * 0.46 + uStormFactor * 0.36, 0.0, 1.55);
            float wakeAgeSum = 0.0;
            float wakeAgeWeight = 0.0;
            vec2 waveShear = (slope0 + slope1 * 0.55) * (0.48 + uWaveHeight * 0.35) + uWindDir * (vWaveElev * 0.42);
            if (camDist < 260.0) {
                float baseMaxWakeAge = mix(6.8, 3.6, clamp(seaDisperse * 0.65, 0.0, 1.0));
                float wakeTurb = sin(vWorldPos.x * 2.9 + vWorldPos.z * 2.3 - uTime * 3.4) * 0.5
                    + cos(vWorldPos.x * 5.7 - vWorldPos.z * 4.1 + uTime * 2.1) * 0.5;
                float swirlTurb = sin(vWorldPos.x * 1.4 - vWorldPos.z * 1.7 + uTime * 1.8) * 0.55
                    + cos(vWorldPos.x * 3.8 + vWorldPos.z * 3.2 - uTime * 2.7) * 0.45;
                for (int i = 0; i < 56; i++) {
                    vec4 wp = uWakePoints[i];
                    float wScale = max(uWakeDirs[i].z, 0.50);
                    float persistScale = max(uWakeDirs[i].w, 0.65);
                    float maxWakeAge = baseMaxWakeAge * persistScale;
                    float age = uTime - wp.z;
                    if (age <= 0.002 || age > maxWakeAge || wp.w <= 0.05) continue;

                    vec2 delta = vWorldPos.xz - wp.xy;
                    float maxNodeRad = 9.0 * max(1.0, wScale * 0.95);
                    if (dot(delta, delta) > maxNodeRad * maxNodeRad) continue;

                    vec2 fwd = uWakeDirs[i].xy;
                    vec2 right = vec2(-fwd.y, fwd.x);
                    // Passing swells and wind shear bend & stretch older wake foam while calm water stays crisp
                    vec2 shearedDelta = delta - waveShear * (age * seaDisperse * 0.34);
                    float along = dot(shearedDelta, fwd);
                    float across = dot(shearedDelta, right);

                    float alongWidth = (0.52 * wScale * wScale + 0.72) + age * seaDisperse * 0.52;
                    float alongEnv = exp(-(along * along) / alongWidth);
                    if (alongEnv < 0.01) continue;

                    float rootW = sqrt(wScale);
                    float hullMassMix = smoothstep(0.55, 4.2, wScale);
                    float decayRate = (0.28 + seaDisperse * 0.24) / persistScale;
                    float speedBoost = clamp(wp.w, 0.25, 2.85);
                    float lifeFade = smoothstep(0.002, 0.024, age) * exp(-age * decayRate) * speedBoost;
                    float dilute = 1.0 / (1.0 + age * (0.18 + seaDisperse * 0.22));

                    // Organic swirling turbulence breaks stiff straight edges into frothy swirling ribbons
                    float turbShift = (wakeTurb * 0.65 + swirlTurb * 0.35) * (0.055 + age * (0.13 + seaDisperse * 0.15)) * rootW;
                    float acrossTurb = across + turbShift;

                    // Frothy swirling stern prop wash scaled proportionally by vessel beam, weight, and speed
                    float propWidth = (0.19 * wScale) + age * (0.095 * rootW + seaDisperse * 0.24);
                    propWidth *= (1.0 + wakeTurb * 0.20 + swirlTurb * 0.10);
                    float twinSplit = (0.085 * wScale) * exp(-age * 2.2);
                    float propDist = max(abs(acrossTurb) - twinSplit, 0.0);
                    float propMask = exp(-(propDist * propDist) / (propWidth * propWidth)) * alongEnv * lifeFade;
                    float propContrib = propMask * mix(0.68, 0.92, hullMassMix) * dilute;
                    propWashFoam = max(propWashFoam, propContrib);

                    // Guaranteed two-sided symmetric port & starboard Kelvin diverging V-arms scaled to vessel beam
                    float armOffset = (0.46 * wScale) + age * (0.78 * (0.65 + 0.35 * rootW)) * (0.65 + 0.35 * min(speedBoost, 1.8));
                    float armWidth = (0.21 * rootW) + age * (0.10 * rootW + seaDisperse * 0.28);
                    float sideDist = abs(acrossTurb) - armOffset;
                    float armEnv = exp(-(sideDist * sideDist) / (armWidth * armWidth)) * alongEnv * lifeFade;

                    float wavePhase = sideDist * (6.8 / rootW);
                    float slopeMag = armEnv * (-sin(wavePhase) * 0.36 - (sideDist / max(armWidth * armWidth, 0.05)) * cos(wavePhase) * 0.06);
                    float sideSign = (across >= 0.0) ? 1.0 : -1.0;
                    wakeSlope += right * (sideSign * slopeMag);
                    float armContrib = armEnv * (1.0 - smoothstep(0.18, max(maxWakeAge, 0.20), age)) * mix(0.56, 0.90, hullMassMix) * dilute;
                    kelvinCrestFoam = max(kelvinCrestFoam, armContrib);

                    float contrib = max(propContrib, armContrib);
                    if (contrib > 0.02) {
                        wakeAgeSum += age * contrib;
                        wakeAgeWeight += contrib;
                    }
                }
            }

            // 3. Macro interactive touch & prop splashdown ripples + high-frequency procedural capillary rain rings
            vec2 rippleSlope = vec2(0.0);
            float touchFoam = 0.0;
            if (camDist < 62.0) {
                for (int i = 0; i < 24; i++) {
                    vec4 r = uRipples[i];
                    float age = uTime - r.z;
                    if (age <= 0.0 || age > 2.8 || r.w <= 0.001) continue;
                    vec2 diff = vWorldPos.xz - r.xy;
                    float dist = length(diff) + 0.001;
                    float waveFront = age * 2.15;
                    float d = dist - waveFront;
                    if (abs(d) > 1.35) continue;
                    float env = exp(-d * d * 2.65) * exp(-age * 1.35) * r.w;
                    float arg = d * 8.2;
                    float slope = env * (cos(arg) * 2.1 - sin(arg) * 1.2 * d) / dist;
                    rippleSlope += diff * slope;
                    touchFoam = max(touchFoam, env * 0.44 * (1.0 - smoothstep(0.0, 0.95, age)));
                }
            }

            float rainDistFade = (1.0 - smoothstep(14.0, 48.0, camDist)) * smoothstep(0.02, 0.22, max(pixelDepth, 0.0));
            vec2 rainSlope = computeCapillaryRainSlope(vWorldPos.xz, uTime, uRainIntensity, rainDistFade);

            // Sample hybrid baked coastal SDF & dynamic swash/breaker bore if in coastal domain
            vec4 coastalData = vec4(1.0, 0.5, 0.0, 1.0);
            vec4 swashData = vec4(0.0);
            vec2 breakerSlope = vec2(0.0);
            if (uMode == 1 && uHasCoastalSwash == 1) {
                vec2 coastalUv = vec2((vWorldPos.x + 96.0) / 192.0, (vWorldPos.z + 80.0) / 136.0);
                if (coastalUv.x > 0.01 && coastalUv.x < 0.99 && coastalUv.y > 0.01 && coastalUv.y < 0.99) {
                    coastalData = texture(uCoastalTex, coastalUv);
                    swashData = texture(uSwashTex, coastalUv);
                    vec2 surfDir = normalize(coastalData.gb * 2.0 - 1.0 + vec2(1e-4, 0.0));
                    // Peeling shoreward breaker front tilts surface toward the beach for luminous sunlit curls
                    breakerSlope = surfDir * (swashData.a * 0.58);
                }
            }

            // Reconstruct smooth liquid per-pixel FFT surface normal
            vec2 totalSlope = slope0 + slope1 + microSlope + wakeSlope + rippleSlope + rainSlope + breakerSlope;
            vec3 N = normalize(vec3(-totalSlope.x, 1.0, -totalSlope.y));

            // 4. UNDERWATER UNDERSIDE PATH (Snell's Window + Total Internal Reflection)
            bool cameraBelowSurface = (uCamPos.y < vWorldPos.y - 0.01) && (dot(N, V) < 0.0);
            if (cameraBelowSurface) {
                vec3 Ndown = -N;
                float cosI = clamp(dot(Ndown, V), 0.0, 1.0);
                float eta = 1.3333;
                float sinT2 = eta * eta * (1.0 - cosI * cosI);
                float snellMask = 1.0 - smoothstep(0.86, 1.02, sinT2);

                vec3 refrRay = refract(-V, Ndown, eta);
                if (length(refrRay) < 0.01) refrRay = vec3(0.0, 1.0, 0.0);
                vec3 refrSky = computeSkyWithClouds(vWorldPos, normalize(vec3(refrRay.x, max(refrRay.y, 0.04), refrRay.z)), sunDir, uStormFactor, uCloudCoverage, uTime, true);
                refrSky *= vec3(0.82, 0.96, 1.06);

                vec3 tirCol = mix(vec3(0.008, 0.14, 0.25), vec3(0.03, 0.38, 0.48), clamp(cosI * 1.3, 0.0, 1.0)) * mix(0.24, 1.0, dayF);
                float underCaust = causticPattern(vWorldPos.xz * 0.65 + Ndown.xz * 0.8, uTime);
                tirCol += vec3(0.10, 0.46, 0.50) * underCaust * 0.36 * mix(0.20, 1.0, dayF) * cloudVis;

                float ringBand = smoothstep(0.75, 0.94, sinT2) * (1.0 - smoothstep(0.94, 1.06, sinT2));
                vec3 colUnder = mix(tirCol, refrSky, snellMask) + vec3(0.35, 0.84, 0.98) * ringBand * 0.34 * mix(0.28, 1.0, dayF);

                float uFog = 1.0 - exp(-camDist * (0.065 / max(uWaterClarity, 0.25)));
                vec3 deepUnderFog = vec3(0.008, 0.16, 0.28) * mix(0.24, 1.0, dayF);
                colUnder = mix(colUnder, deepUnderFog, clamp(uFog, 0.0, 0.92));
                fragColor = vec4(acesToneMap(colUnder * 1.15), 0.97);
                return;
            }

            // 5. ABOVE-WATER PATH: Physically-Based Schlick Fresnel & Vivid Sky Reflection
            float NdotV = max(dot(N, V), 0.0);
            float F0 = 0.020;
            float fresnel = clamp((F0 + (1.0 - F0) * pow(max(1.0 - NdotV, 0.0001), 4.6)) * uFresnelStrength, 0.0, 0.94);

            vec3 R = reflect(-V, N);
            R.y = max(R.y, 0.004);
            vec3 reflectedSky = computeSkyWithClouds(vWorldPos, normalize(R), sunDir, uStormFactor, uCloudCoverage, uTime, false);

            // Real-Time Optimized Planar Water Reflections of Island Cliffs, Swaying Palms, Rocks & Patrol Cruiser
            vec3 finalReflection = reflectedSky;
            float planarCoverage = 0.0;
            if (uHasPlanarRefl == 1 && vReflClip.w > 0.02) {
                vec2 baseReflUv = (vReflClip.xy / vReflClip.w) * 0.5 + 0.5;
                vec2 reflPerturb = totalSlope * (0.040 / (1.0 + camDist * 0.024));
                vec2 reflUv = baseReflUv + reflPerturb;
                float edgeMask = smoothstep(0.0, 0.07, reflUv.x) * (1.0 - smoothstep(0.93, 1.0, reflUv.x))
                    * smoothstep(0.0, 0.07, reflUv.y) * (1.0 - smoothstep(0.93, 1.0, reflUv.y));
                float distFade = 1.0 - smoothstep(45.0, 105.0, camDist);
                float planarWeight = edgeMask * distFade * (1.0 - uStormFactor * 0.35);
                if (planarWeight > 0.01) {
                    vec3 planarDisp = texture(uReflTex, clamp(reflUv, vec2(0.002), vec2(0.998))).rgb;
                    // Smooth inverse-ACES remap preserves sunlit vibrancy of palms, cliffs & boat without double-crushing
                    vec3 planarLinear = planarDisp / max(1.16 - planarDisp * 0.78, 0.22);
                    planarCoverage = clamp(planarWeight * 0.90, 0.0, 0.92);
                    finalReflection = mix(reflectedSky, planarLinear, planarCoverage);
                }
            }

            // 6. True Screen-Space Chromatic Snell Refraction & Physical Beer-Lambert RGB Depth Absorption
            float safeDepth = max(pixelDepth, 0.0);
            float NdotL = max(dot(N, L), 0.0);
            float waterSunShadowRaw = sampleSunShadowRaw(vWorldPos, N, L);
            float waterSunVis = cloudVis * mix(0.32, 1.0, waterSunShadowRaw);
            float lightBodyScale = mix(0.22, 1.0, dayF) * mix(0.54, 1.0, waterSunVis);
            vec3 shallowScatter = mix(vec3(0.014, 0.58, 0.66), vec3(0.05, 0.26, 0.34), uStormFactor) * lightBodyScale;
            vec3 deepScatter = mix(vec3(0.005, 0.065, 0.21), vec3(0.016, 0.055, 0.11), uStormFactor) * lightBodyScale;
            float clarity = max(uWaterClarity, 0.20);

            float rawWaterDist = safeDepth;
            float refrWaterDist = safeDepth;
            vec3 waterBody;

            if (uHasSceneRefraction == 1) {
                vec2 screenUv = clamp(gl_FragCoord.xy * uInvViewport, vec2(0.001), vec2(0.999));
                float waterLinearZ = linearizeDepth(gl_FragCoord.z, uNearFar.x, uNearFar.y);
                float sceneLinearZ = linearizeDepth(texture(uSceneDepthTex, screenUv).r, uNearFar.x, uNearFar.y);
                rawWaterDist = max(sceneLinearZ - waterLinearZ, 0.0);

                // Snell refraction UV perturbation with above-water hull/rock/beach rejection (zero bleed!)
                float refrDistScale = clamp(rawWaterDist * 0.18, 0.0, 1.0);
                vec2 refrOffset = N.xz * (0.030 * refrDistScale / max(1.0 + camDist * 0.032, 1.0));
                vec2 refrUv = clamp(screenUv + refrOffset, vec2(0.002), vec2(0.998));
                float refrSceneZ = linearizeDepth(texture(uSceneDepthTex, refrUv).r, uNearFar.x, uNearFar.y);
                if (refrSceneZ < waterLinearZ - 0.02) {
                    refrUv = screenUv;
                    refrSceneZ = sceneLinearZ;
                    refrOffset = vec2(0.0);
                }
                refrWaterDist = max(refrSceneZ - waterLinearZ, 0.0);

                // Shallow RGB chromatic Snell dispersion + accurate smooth inverse-ACES linear decode (no double-tonemapping washout!)
                vec2 dispVec = refrOffset * (0.14 * (1.0 - smoothstep(2.5, 9.0, refrWaterDist)));
                vec2 uvR = clamp(refrUv + dispVec, vec2(0.002), vec2(0.998));
                vec2 uvB = clamp(refrUv - dispVec, vec2(0.002), vec2(0.998));
                vec3 refrDisplay = vec3(
                    texture(uSceneColorTex, uvR).r,
                    texture(uSceneColorTex, refrUv).g,
                    texture(uSceneColorTex, uvB).b
                );
                vec3 refrLinear = refrDisplay / max(1.16 - refrDisplay * 0.78, 0.22);

                // Physical RGB Beer-Lambert. Jerlov types replace the artist clarity curve.
                vec3 absorptionCoeff = (uColorMode == 1)
                    ? uJerlovAbsorb
                    : (vec3(0.46, 0.14, 0.055) / clarity);
                vec3 transmittance = exp(-refrWaterDist * absorptionCoeff);
                float deepTurbidity = exp(-refrWaterDist * ((uMode == 0 ? 0.38 : 0.11) / clarity));

                float scatterMix = exp(-refrWaterDist * (0.28 / clarity));
                vec3 waterScatter = mix(deepScatter, shallowScatter, clamp(scatterMix, 0.0, 1.0));
                waterScatter *= (0.68 + 0.44 * NdotL);

                waterBody = mix(waterScatter, refrLinear * (0.94 + 0.12 * NdotL), transmittance * deepTurbidity);

                // Fixed & streamlined SSR: proper NDC [-1,1]->[0,1] depth remap, linear HDR decode, and planar early-out
                if (uSsrSteps > 0 && camDist < 85.0 && planarCoverage < 0.72) {
                    vec3 rd = normalize(R);
                    vec3 marchPos = vWorldPos + rd * 0.55;
                    float stepLen = 0.80;
                    for (int s = 0; s < 14; s++) {
                        if (s >= uSsrSteps) break;
                        marchPos += rd * stepLen;
                        stepLen *= 1.22;
                        vec4 clip = uViewProj * vec4(marchPos, 1.0);
                        if (clip.w <= 0.05) break;
                        vec2 suv = (clip.xy / clip.w) * 0.5 + 0.5;
                        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) break;
                        float rayDepth01 = (clip.z / clip.w) * 0.5 + 0.5;
                        if (rayDepth01 <= 0.0 || rayDepth01 >= 0.9999) break;
                        float sceneZ = linearizeDepth(texture(uSceneDepthTex, suv).r, uNearFar.x, uNearFar.y);
                        float rayZ = linearizeDepth(rayDepth01, uNearFar.x, uNearFar.y);
                        float gap = rayZ - sceneZ;
                        if (sceneZ > waterLinearZ + 0.12 && sceneZ < uNearFar.y * 0.94 && gap > 0.0 && gap < stepLen * 1.85) {
                            vec3 hitDisp = texture(uSceneColorTex, suv).rgb;
                            vec3 hitLinear = hitDisp / max(1.16 - hitDisp * 0.78, 0.22);
                            float fade = 1.0 - float(s) / float(max(uSsrSteps, 1));
                            float edgeFade = smoothstep(0.0, 0.08, suv.x) * (1.0 - smoothstep(0.92, 1.0, suv.x))
                                * smoothstep(0.0, 0.08, suv.y) * (1.0 - smoothstep(0.92, 1.0, suv.y));
                            float roughFade = 1.0 - smoothstep(35.0, 85.0, camDist);
                            float ssrWeight = clamp(fade * edgeFade * roughFade * (1.0 - planarCoverage * 0.55), 0.0, 0.72);
                            finalReflection = mix(finalReflection, hitLinear, ssrWeight);
                            break;
                        }
                    }
                }
            } else {
                float absorb = exp(-safeDepth * (0.34 / clarity));
                waterBody = mix(deepScatter, shallowScatter, clamp(absorb, 0.0, 1.0));
                if (uColorMode == 1) {
                    float path = safeDepth / max(dot(V, vec3(0.0, 1.0, 0.0)), 0.22);
                    waterBody *= exp(-uJerlovAbsorb * path);
                }
                waterBody *= (0.68 + 0.44 * NdotL);
                if (uMode == 1 && safeDepth < 6.5) {
                    float cShimmer = causticPattern(vWorldPos.xz * 0.58 + N.xz * 0.42, uTime);
                    waterBody += vec3(0.08, 0.44, 0.44) * cShimmer * absorb * uCausticIntensity * 0.36;
                }
            }

            // 7. Luminous Jade-Emerald Backlit Subsurface Scattering (SSS) through wave crests & peeling shore breakers
            vec3 backLightDir = normalize(L + N * 0.46);
            float sssView = pow(clamp(dot(V, -backLightDir), 0.0001, 1.0), 2.6);
            float thinCrest = smoothstep(-0.06, 0.78, vWaveElev + 0.18 + fold0 * 0.32 + fold1 * 0.24 + swashData.a * 0.45);
            vec3 sssColor = mix(vec3(0.018, 0.80, 0.68), vec3(0.035, 0.46, 0.44), uStormFactor);
            waterBody += sssColor * (sssView * 0.94 + 0.24 * (1.0 - NdotV * 0.45)) * thinCrest * uSubsurfaceIntensity * (1.0 - uStormFactor * 0.20) * mix(0.18, 1.0, dayF) * waterSunVis * 0.62;

            vec3 color = mix(waterBody, finalReflection, fresnel);

            // 8. Slope-Variance (Toksvig) GGX Micro-Facet Sparkling Sun / Moon Glitter Path (occluded by clouds & sun shadow map!)
            vec3 H = normalize(L + V);
            float NdotH = max(dot(N, H), 0.0001);
            float slopeVar = clamp(dot(microSlope, microSlope) * 0.14, 0.0, 0.075);
            float distBroaden = (1.0 - microFade) * 0.048;
            float ggxSharpAlpha = clamp(mix(0.024, 0.088, uStormFactor) + distBroaden + slopeVar, 0.020, 0.18);
            float ggxBroadAlpha = clamp(mix(0.120, 0.24, uStormFactor) + distBroaden * 0.5, 0.10, 0.30);

            float sunsetWarmth = (1.0 - smoothstep(0.04, 0.34, clamp(sunDir.y, -0.2, 1.0))) * (1.0 - uStormFactor * 0.75);
            float sparkle = distributionGGX(NdotH, ggxSharpAlpha) * mix(0.016, 0.024, sunsetWarmth);
            float sheen = distributionGGX(NdotH, ggxBroadAlpha) * mix(0.020, 0.031, sunsetWarmth);
            float sunEnergy = (sparkle + sheen) * clamp(NdotL * 1.35 + 0.20, 0.0, 1.0) * (0.30 + 0.70 * fresnel + 0.24);
            float glitterFarTaper = smoothstep(0.0, 0.65, vFarFade) * (1.0 - smoothstep(140.0, 380.0, camDist));
            vec3 celestialTint = getCelestialLightColor(sunDir, uStormFactor);
            float glitterScale = mix(0.72, 1.0, dayF) * cloudVis * mix(0.08, 1.0, waterSunShadowRaw) * glitterFarTaper;
            color += celestialTint * min(sunEnergy, 5.8) * (1.0 - uStormFactor * 0.56) * glitterScale;

            // 9. Two-Layer Aerated Ocean Foam (Submerged Turquoise Bubble Apron + Sunlit Micro-Bumped Whitecap Froth)
            vec2 flow1 = uWindDir * (uTime * (0.26 + uWindSpeed * 0.022));
            vec2 flow2 = perpWind * (uTime * 0.18);
            float lace = computeCellularBubbleLace(vWorldPos.xz, flow1, flow2, fineFade);

            // Wind-stretched Langmuir foam streaks aligned downwind
            vec2 windSpace = vec2(dot(vWorldPos.xz, uWindDir), dot(vWorldPos.xz, perpWind));
            vec2 streakUv = vec2(windSpace.x * 0.42 - uTime * (0.18 + uWindSpeed * 0.016), windSpace.y * 1.90);
            float streakLace = valueNoise(streakUv * 2.05) * 0.58 + valueNoise(streakUv * 4.65 + vec2(3.7, 1.9)) * 0.42;
            float combinedLace = mix(lace, streakLace, 0.36);

            // Breaking crest whitecaps + wispy trailing lace
            float temporalFold = max(fold0 * 0.94, fold1 * 0.86);
            float crestSignal = temporalFold + max(vWaveElev - 0.38, 0.0) * 0.055;
            float crestFoam;
            if (uUseWorldFields == 1) {
                vec2 foamUv = (vWorldPos.xz - uFoamOrigin) / max(uFoamWorldSize, 1.0);
                float worldFoam = 0.0;
                if (foamUv.x > 0.0 && foamUv.x < 1.0 && foamUv.y > 0.0 && foamUv.y < 1.0) {
                    worldFoam = texture(uFoamTex, foamUv).r;
                }
                float worldBreakup = clamp(seaDisperse * 0.42, 0.0, 0.65);
                float worldLace = mix(lace, combinedLace, clamp(0.32 + worldBreakup * 0.68, 0.0, 1.0));
                float erodedWorld = smoothstep(0.06 + worldBreakup * 0.14, 0.62, worldFoam * (0.42 + 0.95 * worldLace)) * 0.88;
                crestFoam = clamp(erodedWorld, 0.0, 1.0);
            } else {
                float foamCore = smoothstep(uFoamThreshold + 0.12, uFoamThreshold + 0.42, crestSignal + (lace - 0.52) * 0.24);
                float foamTrail = smoothstep(uFoamThreshold - 0.05, uFoamThreshold + 0.26, crestSignal * 0.88 + (combinedLace - 0.46) * 0.32)
                    * smoothstep(0.36, 0.70, combinedLace) * 0.58;
                crestFoam = clamp(max(foamCore, foamTrail), 0.0, 1.0);
            }

            // Drifting symmetric Kelvin V-wake with frothy swirling breakup & natural cellular lace gaps
            float wakeAge = (wakeAgeWeight > 0.001) ? (wakeAgeSum / wakeAgeWeight) : 0.0;
            float disperseBreakup = clamp(wakeAge * (0.16 + seaDisperse * 0.24), 0.0, 0.90);
            float wakePattern = mix(lace, combinedLace, clamp(0.30 + disperseBreakup * 0.70, 0.0, 1.0));
            float propSat = propWashFoam / (0.65 + propWashFoam * 0.55);
            float armSat = kelvinCrestFoam / (0.65 + kelvinCrestFoam * 0.55);
            float propLace = smoothstep(0.16 + disperseBreakup * 0.18, 0.56 + disperseBreakup * 0.14, propSat * (0.12 + wakePattern * 1.28))
                * (0.94 - disperseBreakup * 0.22);
            float armLace = smoothstep(0.16 + disperseBreakup * 0.18, 0.54 + disperseBreakup * 0.14, armSat * (0.14 + wakePattern * 1.26))
                * (0.90 - disperseBreakup * 0.22);
            float rippleLace = smoothstep(0.24, 0.68, touchFoam * (0.50 + lace * 0.85)) * 0.50;
            float wakeFoam = clamp(max(propLace, max(armLace, rippleLace)), 0.0, 1.0);

            // View-angle-corrected waterline contact foam (vertical depth avoids camera-side hull skew!)
            float contactFoam = 0.0;
            if (uHasSceneRefraction == 1) {
                float vertContactDepth = min(rawWaterDist, refrWaterDist) * clamp(V.y, 0.30, 1.0);
                float contactEnergy = clamp(0.24 + uWindSpeed * 0.032 + uWaveHeight * 0.38 + abs(vWaveElev) * 1.25 + uStormFactor * 0.38, 0.22, 1.0);
                float contactPulse = 0.84 + 0.16 * sin(uTime * 2.6 - vertContactDepth * 7.5 + lace * 3.2);
                float tightRing = (1.0 - smoothstep(0.0, 0.11, vertContactDepth)) * smoothstep(0.22, 0.72, lace);
                float laceHalo = (1.0 - smoothstep(0.03, 0.34, vertContactDepth)) * smoothstep(0.38, 0.76, lace);
                contactFoam = clamp(max(tightRing * 0.82, laceHalo * 0.64) * contactPulse * contactEnergy, 0.0, 0.85);
            }

            // Natural Wave- & Environment-Driven Coastal Surf (driven by live FFT crests, wind exposure & cove shelter)
            float shoreFoam = 0.0;
            if (uMode == 1 && safeDepth < 4.0) {
                // Analytical outward beach normal from seabed gradient (points land -> sea)
                float sbDx = getSeabedHeight(vWorldPos.xz + vec2(0.35, 0.0), 1) - pixelSeabed;
                float sbDz = getSeabedHeight(vWorldPos.xz + vec2(0.0, 0.35), 1) - pixelSeabed;
                vec2 shoreOutward = normalize(-vec2(sbDx, sbDz) + vec2(1e-5, 0.0));

                // Incoming waves travel along uWindDir; coasts facing into -uWindDir take full surf impact
                float windFacing = dot(shoreOutward, -uWindDir);
                float windExposure = mix(0.24, 1.22, smoothstep(-0.65, 0.75, windFacing));

                // Sheltered crescent lagoon inside the wide ~115m coastal bay naturally calms incoming swell
                vec2 bayVec = (vWorldPos.xz - vec2(0.0, -14.0)) / vec2(22.0, 14.0);
                float inBay = exp(-dot(bayVec, bayVec));
                float shelterFactor = 1.0 - inBay * 0.52;

                float seaEnergy = clamp(uWaveHeight * 0.62 + uWindSpeed * 0.032 + uStormFactor * 0.45, 0.07, 1.38);
                float localSurfEnergy = clamp(seaEnergy * windExposure * shelterFactor, 0.05, 1.45);

                // Irregular wave-set grouping breaks the shoreline into staggered independent wave tongues with clear gaps
                vec2 windFlow = uWindDir * (uTime * (0.14 + uWindSpeed * 0.015));
                float setGroupA = valueNoise(vWorldPos.xz * 0.12 - windFlow);
                float setGroupB = valueNoise(vWorldPos.xz * 0.27 + vec2(4.1, -2.7) - windFlow * 1.35);
                float setWarp = (setGroupA * 2.9 + setGroupB * 1.65) - 2.2;
                float setEnvelope = smoothstep(0.24, 0.76, setGroupA * 0.65 + setGroupB * 0.35);

                // Actual incoming FFT wave crest & steepness trigger shoaling breakers naturally
                float waveArrival = clamp((vWaveElev + 0.03) * (2.4 + localSurfEnergy * 1.6) + max(fold0, fold1) * 0.95, 0.0, 1.5);
                float surfFreq = 2.6 + localSurfEnergy * 0.9;
                float surfSpeed = 1.15 + localSurfEnergy * 1.15;
                float surgeWave = sin(safeDepth * surfFreq - uTime * surfSpeed + setWarp) * 0.5 + 0.5;
                float secondaryWave = sin(safeDepth * (surfFreq * 1.62) - uTime * (surfSpeed * 0.78) - setWarp * 0.75 + 1.7) * 0.5 + 0.5;

                // Offshore shoaling breaker zone widens only when wind/wave energy is high
                float breakerOuter = 0.55 + localSurfEnergy * 1.75;
                float breakerBand = smoothstep(0.18, 0.55 + localSurfEnergy * 0.35, safeDepth) * (1.0 - smoothstep(breakerOuter * 0.55, breakerOuter, safeDepth));
                float breakerTrigger = smoothstep(0.46 - localSurfEnergy * 0.14, 0.92, surgeWave * (0.55 + waveArrival * 0.58) * (0.45 + setEnvelope * 0.85));
                float rollerFoam = breakerBand * breakerTrigger * smoothstep(0.16, 0.65, localSurfEnergy) * (0.46 + 0.54 * lace);

                // Broken, uneven swash tongue laps up the wet sand only where waves actually wash in (clear sand gaps between tongues!)
                float swashReach = 0.14 + localSurfEnergy * 0.68 + waveArrival * 0.32;
                float swashZone = 1.0 - smoothstep(0.01, swashReach, safeDepth);
                float swashPulse = max(surgeWave * setEnvelope, secondaryWave * (0.42 + 0.58 * setGroupB) * 0.72);
                float swashLace = swashZone * smoothstep(0.22, 0.84, swashPulse * (0.48 + waveArrival * 0.55 + localSurfEnergy * 0.42)) * smoothstep(0.24, 0.68, lace);

                // Delicate intermittent waterline edge wisp (no solid 360-degree painted ring!)
                float wetEdgeReach = 0.05 + localSurfEnergy * 0.11 + swashPulse * 0.08;
                float wetEdgeWisp = (1.0 - smoothstep(0.0, wetEdgeReach, safeDepth)) * smoothstep(0.32, 0.78, lace * (0.65 + swashPulse * 0.55)) * clamp(0.22 + localSurfEnergy * 0.72, 0.22, 0.95);

                shoreFoam = clamp(max(max(rollerFoam, swashLace * 0.92), wetEdgeWisp), 0.0, 1.0);
                // Couple real-time SDF-refracted receding swash foam ribbons & peeling breaker bores
                if (uHasCoastalSwash == 1) {
                    float dynSwashRibbon = swashData.g * smoothstep(0.24, 0.72, lace) * 0.95;
                    float dynBoreCrest = swashData.a * (0.48 + 0.52 * lace) * 0.92;
                    shoreFoam = clamp(max(shoreFoam, max(dynSwashRibbon, dynBoreCrest)), 0.0, 1.0);
                }
                // Feather shoreline foam smoothly to zero before safeDepth == 4.0 to eliminate hard outer contour lines
                float outerShoreFade = 1.0 - smoothstep(2.6, 3.95, safeDepth);
                shoreFoam *= outerShoreFade;
            }

            float rawFoam = clamp(max(max(crestFoam, max(shoreFoam, contactFoam)), wakeFoam), 0.0, 1.0);

            // Layer 1: Submerged aerated turquoise bubble cloud apron surrounding every whitecap & wake
            float apronMask = smoothstep(0.08, 0.58, rawFoam) * (0.58 + 0.42 * lace);
            vec3 apronCol = mix(vec3(0.18, 0.72, 0.76), vec3(0.30, 0.48, 0.54), uStormFactor) * mix(0.22, 1.0, dayF);
            color = mix(color, apronCol * (0.72 + 0.34 * NdotL * waterSunVis), apronMask * 0.48);

            // Layer 2: Normal-Mapped 3D Sunlit Frothy Whitecap Core (bumped foam micro-relief + crevice self-shadow + sun shadow map)
            float foamCap = smoothstep(0.26, 0.84, rawFoam * (0.78 + 0.38 * lace));
            if (foamCap > 0.005) {
                // Finite-difference cellular lace gradient builds tactile 3D foam micro-normals
                float laceX = computeCellularBubbleLace(vWorldPos.xz + vec2(0.09, 0.0), flow1, flow2, fineFade);
                float laceZ = computeCellularBubbleLace(vWorldPos.xz + vec2(0.0, 0.09), flow1, flow2, fineFade);
                vec3 foamN = normalize(N + vec3((lace - laceX) * 2.8, 0.0, (lace - laceZ) * 2.8) * (0.35 + 0.65 * fineFade));
                float foamNdotL = max(dot(foamN, L), 0.0);
                float foamNdotH = max(dot(foamN, H), 0.0001);
                float foamCrevice = 0.80 + 0.22 * lace;
                vec3 foamSunCol = celestialTint * mix(0.95, 1.04, dayF);
                vec3 foamShadowCol = getCelestialAmbient(sunDir, uStormFactor, 0.75) * 1.42;
                vec3 foamShaded = mix(foamShadowCol, foamSunCol, clamp((0.28 + 0.78 * foamNdotL) * waterSunVis, 0.0, 1.0)) * foamCrevice;
                float foamSpec = pow(foamNdotH, 48.0) * 0.30 * (1.0 - uStormFactor * 0.65) * cloudVis * waterSunShadowRaw;
                color = mix(color, foamShaded + celestialTint * foamSpec, foamCap * 0.90);
            }

            float totalFoam = max(foamCap, apronMask * 0.42);

            // 10. Seamless Atmospheric Horizon Match with Soft Haze (matching SKY_FRAG at dir.y -> 0, scaled cleanly for Sky Fly altitude)
            vec3 viewToPixel = normalize(vWorldPos - uCamPos);
            vec3 horizDir = normalize(vec3(viewToPixel.x, max(viewToPixel.y, 0.0002), viewToPixel.z));
            float altFogLift = max(uCamPos.y - 18.0, 0.0) * 1.45;
            float fogDist = max(camDist - (40.0 + altFogLift), 0.0);
            float fogRate = mix(0.0040, 0.0058, clamp(uAtmosphereHaze, 0.0, 1.0)) * (1.0 + uStormFactor * 0.22);
            float distFog = 1.0 - exp(-pow(fogDist * fogRate, 1.80));
            float horizonLock = smoothstep(260.0 + altFogLift, 560.0 + altFogLift * 1.5, camDist);
            float rimLock = 1.0 - smoothstep(0.0, 0.72, vFarFade);
            float fogAmt = clamp(max(distFog, max(horizonLock, rimLock)), 0.0, 1.0);
            vec3 horizonSky = computeAtmosphereSky(horizDir, sunDir, uStormFactor, uAtmosphereHaze, uTime, false);
            color = mix(color, horizonSky, fogAmt);

            // Seamless shoreline feathering when using screen-space refraction; full opaque refraction body
            float alpha = 1.0;
            if (uHasSceneRefraction == 1) {
                if (uMode == 1) {
                    float edgeFeather = smoothstep(0.0, 0.08, min(rawWaterDist, safeDepth));
                    alpha = clamp(max(edgeFeather, totalFoam * 0.92), 0.0, 1.0);
                } else {
                    alpha = 1.0;
                }
            } else if (uMode == 1) {
                float edgeFeather = smoothstep(-0.02, 0.16, pixelDepth);
                float depthOpacity = 1.0 - exp(-safeDepth * (0.70 / max(uWaterClarity, 0.24)));
                float surfaceAlpha = max(depthOpacity, max(fresnel * 0.86, totalFoam * 0.96));
                alpha = clamp(edgeFeather * max(surfaceAlpha, 0.34), 0.0, 1.0);
            }

            float exposureScale = mix(1.16, 1.12, fogAmt);
            fragColor = vec4(acesToneMap(color * exposureScale), alpha);
        }
    """

    // =========================================================================
    // 4. SOLID PROP, PATROL CRUISER GLASS, VOLCANIC ROCK & TANK SHADER
    // =========================================================================
    const val SOLID_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;

        uniform mat4 uModel;
        uniform mat4 uViewProj;

        out vec3 vWorldPos;
        out vec3 vNormal;
        out vec3 vLocalPos;

        void main() {
            vLocalPos = aPos;
            vec4 world = uModel * vec4(aPos, 1.0);
            vWorldPos = world.xyz;
            vNormal = normalize(mat3(uModel) * aNormal);
            gl_Position = uViewProj * world;
        }
    """

    val SOLID_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler2DShadow;
        precision highp sampler3D;
        in vec3 vWorldPos;
        in vec3 vNormal;
        in vec3 vLocalPos;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform vec4 uColor;
        uniform vec3 uAccentColor;
        uniform int uPatternType; // 0..14 vessels/props/glass, 15=weathered timber pier, 16=iridescent reef fish
        uniform float uTime;
        uniform float uStormFactor;
        uniform int uClipMode;
        uniform int uCameraUnderwater;
        uniform sampler2D uNormTex0;
        uniform float uTileL0;
        uniform float uCausticIntensity;
        uniform float uWaterClarity;
        uniform sampler3D uCloudVolTex;
        uniform int uCloudType;
        uniform float uCloudCoverage;
        uniform float uCloudAltitude;
        uniform float uAtmosphereHaze;
        uniform int uCloudShadowsEnabled;
        uniform vec2 uWindDir;
        uniform float uWindSpeed;

        $GLSL_TONEMAP_COMMON
        $GLSL_SHADOW_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        void main() {
            if (uClipMode == 1 && vWorldPos.y < -0.08) discard;

            vec3 N = normalize(vNormal);
            if (uPatternType == 14 && !gl_FrontFacing) {
                N = -N;
            }
            vec3 sunDir = normalize(uSunDir);
            vec3 L = getCelestialLightDir(sunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            vec3 H = normalize(L + V);
            vec2 windDir = (length(uWindDir) > 0.001) ? normalize(uWindDir) : vec2(0.0, 1.0);

            if (uPatternType == 7) {
                fragColor = vec4(uColor.rgb, uColor.a);
                return;
            }

            vec3 base = uColor.rgb;
            float specPow = 36.0;
            float specStr = 0.38;

            if (uPatternType == 1) {
                float stripe = step(0.0, sin(vLocalPos.y * 10.5));
                base = mix(uColor.rgb, uAccentColor, stripe);
            } else if (uPatternType == 2) {
                float plank = smoothstep(0.04, 0.12, abs(fract(vLocalPos.y * 3.0 + 0.5) - 0.5));
                float border = step(0.41, max(abs(vLocalPos.x), abs(vLocalPos.z)));
                base = mix(uAccentColor, uColor.rgb * (0.82 + 0.18 * plank), 1.0 - border * 0.55);
            } else if (uPatternType == 3) {
                // Overhauled Patrol Cruiser hull: dark marine antifouling bottom + crisp navy boot-stripe + bright gelcoat white + planked teak cockpit/foredeck
                float bootStripe = smoothstep(0.02, 0.06, vLocalPos.y) * (1.0 - smoothstep(0.11, 0.15, vLocalPos.y));
                float sheerAccent = smoothstep(0.38, 0.42, vLocalPos.y) * (1.0 - smoothstep(0.45, 0.49, vLocalPos.y)) * (1.0 - smoothstep(0.65, 0.82, N.y));
                float teakMask = smoothstep(0.76, 0.92, N.y) * smoothstep(0.16, 0.23, vLocalPos.y);
                float plankSeam = smoothstep(0.06, 0.18, abs(fract(vLocalPos.x * 8.5 + 0.5) - 0.5));
                vec3 teakCol = mix(vec3(0.42, 0.28, 0.14), vec3(0.76, 0.57, 0.35), 0.35 + 0.65 * plankSeam);
                vec3 hullCol = mix(vec3(0.05, 0.13, 0.24), uColor.rgb, smoothstep(0.01, 0.06, vLocalPos.y));
                hullCol = mix(hullCol, uAccentColor, max(bootStripe, sheerAccent * 0.72));
                base = mix(hullCol, teakCol, teakMask * 0.90);
                specPow = mix(84.0, 28.0, teakMask);
                specStr = mix(0.62, 0.22, teakMask);
            } else if (uPatternType == 4) {
                float c1 = abs(sin(vWorldPos.x * 2.4 + uTime * 1.4) * cos(vWorldPos.z * 2.4 - uTime * 1.1));
                float c2 = abs(sin(vWorldPos.x * 3.1 - uTime * 1.1) * cos(vWorldPos.z * 2.9 + uTime * 1.6));
                float caust = pow(clamp(1.0 - c1 * c2, 0.0001, 1.0), 4.0);
                base = base + vec3(0.16, 0.46, 0.58) * caust * 0.65;
            } else if (uPatternType == 5) {
                // Glossy marine pilot cabin / fighter-jet canopy / bridge glazing with sky reflection
                float isFullGlassMesh = 1.0 - smoothstep(0.25, 0.45, uColor.r);
                float cabinWindowBand = smoothstep(0.22, 0.27, vLocalPos.y) * (1.0 - smoothstep(0.66, 0.72, vLocalPos.y)) * step(N.y, 0.68);
                float windowBand = max(cabinWindowBand, isFullGlassMesh);
                vec3 skyRefl = computeAtmosphereSky(reflect(-V, N), sunDir, uStormFactor, uAtmosphereHaze, uTime, true);
                vec3 glassCol = mix(vec3(0.04, 0.09, 0.16), skyRefl, 0.60);
                base = mix(uColor.rgb, glassCol, windowBand);
                specPow = mix(54.0, 165.0, windowBand);
                specStr = mix(0.42, 1.08, windowBand);
            } else if (uPatternType == 6) {
                // Stratified coastal volcanic basalt boulder with crevice darkening, glossy wet splash zone & mossy top
                float grain = fbm2(vWorldPos.xz * 2.1 + vec2(vWorldPos.y * 1.6));
                float strata = sin(vWorldPos.y * 11.0 + grain * 4.2) * 0.5 + 0.5;
                float crevice = valueNoise(vWorldPos.xz * 7.5 + vWorldPos.y * 5.0);
                float wetBase = 1.0 - smoothstep(-0.1, 0.68, vWorldPos.y);
                float moss = smoothstep(0.58, 0.88, N.y) * smoothstep(0.40, 1.20, vWorldPos.y);
                vec3 basalt = mix(uColor.rgb * 0.62, uColor.rgb * 1.08, strata * 0.65 + crevice * 0.35);
                base = mix(basalt, uAccentColor, moss * 0.60);
                base *= mix(1.0, 0.52, wetBase);
                specPow = mix(24.0, 88.0, wetBase);
                specStr = mix(0.16, 0.54, wetBase);
            } else if (uPatternType == 8) {
                // Commercial 41.5m Container Freighter steel hull: copper-red antifouling, crisp white boot-stripe, deep navy freeboard, utility steel deck
                float aboveWaterline = smoothstep(0.36, 0.46, vLocalPos.y);
                float bootStripe = smoothstep(0.38, 0.44, vLocalPos.y) * (1.0 - smoothstep(0.54, 0.62, vLocalPos.y));
                float deckMask = smoothstep(0.76, 0.90, N.y) * smoothstep(2.68, 2.84, vLocalPos.y);
                float plateMod = 0.94 + 0.06 * sin(vLocalPos.z * 1.35);
                vec3 hullCol = mix(uAccentColor, uColor.rgb, aboveWaterline) * plateMod;
                hullCol = mix(hullCol, vec3(0.95, 0.96, 0.98), bootStripe);
                base = mix(hullCol, vec3(0.44, 0.47, 0.50), deckMask * 0.92);
                specPow = mix(34.0, 18.0, deckMask);
                specStr = mix(0.32, 0.16, deckMask);
            } else if (uPatternType == 9) {
                // 16.6m Luxury Superyacht pearl-white finish with dark mirrored ribbon glass on Tier 1/3 & open glazed Tier 2 Upper Bridge
                float hullBoot = smoothstep(0.20, 0.27, vLocalPos.y) * (1.0 - smoothstep(0.36, 0.43, vLocalPos.y));
                float hullWindows = smoothstep(0.84, 0.92, vLocalPos.y) * (1.0 - smoothstep(1.24, 1.32, vLocalPos.y)) *
                    smoothstep(-5.4, -4.2, vLocalPos.z) * (1.0 - smoothstep(4.0, 5.2, vLocalPos.z)) * step(N.y, 0.55);
                float mainGlass = smoothstep(1.94, 2.04, vLocalPos.y) * (1.0 - smoothstep(2.66, 2.76, vLocalPos.y)) * step(N.y, 0.58);
                float bridgeGlass = smoothstep(4.36, 4.44, vLocalPos.y) * (1.0 - smoothstep(4.84, 4.92, vLocalPos.y)) * step(N.y, 0.58);
                float glassBand = max(hullWindows * 0.92, max(mainGlass, bridgeGlass));
                float teakMask = smoothstep(0.78, 0.93, N.y) * (1.0 - smoothstep(1.88, 2.08, vLocalPos.y)) * smoothstep(0.52, 0.70, vLocalPos.y);
                float plankSeam = smoothstep(0.06, 0.18, abs(fract(vLocalPos.x * 4.5 + 0.5) - 0.5));
                vec3 teakCol = mix(vec3(0.46, 0.32, 0.18), vec3(0.78, 0.60, 0.38), 0.35 + 0.65 * plankSeam);
                vec3 skyRefl = computeAtmosphereSky(reflect(-V, N), sunDir, uStormFactor, uAtmosphereHaze, uTime, true);
                vec3 glassCol = mix(vec3(0.03, 0.06, 0.11), skyRefl, 0.62);
                vec3 pearlHull = mix(vec3(0.06, 0.14, 0.24), uColor.rgb, smoothstep(0.18, 0.28, vLocalPos.y));
                pearlHull = mix(pearlHull, uAccentColor, hullBoot);
                pearlHull = mix(pearlHull, teakCol, teakMask * 0.92);
                base = mix(pearlHull, glassCol, glassBand);
                specPow = mix(92.0, 180.0, glassBand);
                specStr = mix(0.68, 1.15, glassBand);
            } else if (uPatternType == 10) {
                // Corrugated 40-ft ISO steel shipping container ribs + structural corner frame seams
                float rib = 0.85 + 0.15 * sin(vLocalPos.z * 14.0 + vLocalPos.x * 14.0);
                float seamZ = smoothstep(0.025, 0.07, abs(fract(vLocalPos.z * 0.394) - 0.5));
                float seamY = smoothstep(0.025, 0.07, abs(fract(vLocalPos.y * 1.00) - 0.5));
                base = uColor.rgb * rib * (0.76 + 0.24 * seamZ * seamY);
                specPow = 26.0;
                specStr = 0.26;
            } else if (uPatternType == 11) {
                // Compact 3.1m Unlimited Racing Hydroplane glossy race livery + carbon-fiber inner tunnel & nose stripe
                float carbonUnder = (1.0 - smoothstep(0.015, 0.07, vLocalPos.y)) +
                    (1.0 - smoothstep(0.28, 0.37, abs(vLocalPos.x))) * (1.0 - smoothstep(0.07, 0.13, vLocalPos.y));
                float raceStripe = smoothstep(0.10, 0.13, abs(vLocalPos.x)) * (1.0 - smoothstep(0.20, 0.23, abs(vLocalPos.x))) *
                    smoothstep(0.13, 0.18, vLocalPos.y);
                vec3 bodyCol = mix(uColor.rgb, uAccentColor, raceStripe);
                base = mix(bodyCol, vec3(0.09, 0.10, 0.12), clamp(carbonUnder, 0.0, 1.0));
                specPow = 128.0;
                specStr = 0.86;
            } else if (uPatternType == 12) {
                // Backlit marine chartplotter / ECDIS / digital telemetry display inside helm console
                vec2 pUv = vLocalPos.xz * 7.5 + vec2(vLocalPos.y * 9.0, vLocalPos.x * 5.0);
                float grid = smoothstep(0.86, 0.96, max(abs(sin(pUv.x * 3.1416)), abs(sin(pUv.y * 3.1416))));
                float sweep = 0.5 + 0.5 * sin(uTime * 2.4 + vLocalPos.x * 16.0 - vLocalPos.y * 12.0);
                float bezel = step(0.88, max(abs(N.y), abs(N.x * 0.35)));
                vec3 screenCol = mix(uAccentColor * 0.24, uColor.rgb, grid * 0.58 + sweep * 0.34);
                screenCol = mix(screenCol, vec3(0.96, 0.68, 0.20), smoothstep(0.76, 0.96, sin(vLocalPos.x * 28.0 + 1.1)) * 0.42);
                vec3 litDisplay = mix(screenCol * 1.24, vec3(0.08, 0.10, 0.13), bezel * 0.72);
                fragColor = vec4(acesToneMap(litDisplay), 1.0);
                return;
            } else if (uPatternType == 13) {
                // Interior walnut/teak console trim & stitched marine upholstery
                float grain = sin(vLocalPos.z * 26.0 + fbm2(vLocalPos.xz * 8.0) * 3.5) * 0.5 + 0.5;
                base = mix(uColor.rgb * 0.86, uAccentColor * (0.90 + 0.16 * grain), 0.36);
                specPow = 32.0;
                specStr = 0.24;
            } else if (uPatternType == 14) {
                // Two-way transparent marine glazing: light sea-green tint + natural Fresnel sky/sun reflections
                float cosTheta = clamp(dot(N, V), 0.0, 1.0);
                float schlick = 0.04 + 0.96 * pow(1.0 - cosTheta, 3.6);
                vec3 skyRefl = computeAtmosphereSky(reflect(-V, N), sunDir, uStormFactor, uAtmosphereHaze, uTime, true);
                float cloudVisGlass = sampleCloudShadow(
                    vWorldPos, sunDir, uCloudType, uCloudCoverage, uCloudAltitude,
                    windDir, uWindSpeed, uTime, uStormFactor, uCloudShadowsEnabled, uCloudVolTex
                );
                vec3 sunColGlass = getCelestialLightColor(sunDir, uStormFactor);
                float glassSpec = pow(max(dot(N, H), 0.0001), 220.0) * 1.65 * cloudVisGlass;
                vec3 tintedGlass = uColor.rgb * (0.28 + 0.34 * getDayFactor(sunDir));
                vec3 glassCol = mix(tintedGlass, skyRefl, clamp(schlick * 1.18, 0.14, 0.92)) + sunColGlass * glassSpec;
                float glassAlpha = clamp(mix(uColor.a, 0.62, schlick) + glassSpec * 0.35, 0.12, 0.72);
                fragColor = vec4(acesToneMap(glassCol * 1.08), glassAlpha);
                return;
            } else if (uPatternType == 15) {
                // Weathered tropical timber pier planks & submerged barnacle-darkened pilings
                float grain = fbm2(vec2(vWorldPos.x * 4.5 + vWorldPos.y * 1.2, vWorldPos.z * 2.2));
                float woodFiber = sin(vWorldPos.x * 22.0 + grain * 5.0) * 0.5 + 0.5;
                vec3 dryWood = mix(uColor.rgb * 0.78, uAccentColor * 1.05, woodFiber * 0.55 + grain * 0.45);
                float wetWaterline = 1.0 - smoothstep(-0.25, 0.55, vWorldPos.y);
                float barnacleBand = (1.0 - smoothstep(-0.85, 0.15, vWorldPos.y)) * smoothstep(0.45, 0.78, valueNoise(vWorldPos.xz * 14.0 + vWorldPos.y * 8.0));
                base = mix(dryWood, dryWood * vec3(0.42, 0.44, 0.38), wetWaterline * 0.85);
                base = mix(base, vec3(0.22, 0.28, 0.20), barnacleBand * 0.55);
                specPow = mix(22.0, 92.0, wetWaterline);
                specStr = mix(0.16, 0.55, wetWaterline);
            } else if (uPatternType == 16) {
                // Iridescent schooling tropical reef fish scales with bright dorsal stripe
                float scaleShimmer = 0.86 + 0.14 * sin(vLocalPos.z * 34.0 + vLocalPos.y * 18.0);
                float belly = 1.0 - smoothstep(-0.08, 0.12, vLocalPos.y);
                base = mix(uColor.rgb * scaleShimmer, vec3(0.92, 0.96, 0.98), belly * 0.48);
                specPow = 110.0;
                specStr = 0.72;
            }

            float cloudVis = sampleCloudShadow(
                vWorldPos, sunDir, uCloudType, uCloudCoverage, uCloudAltitude,
                windDir, uWindSpeed, uTime, uStormFactor, uCloudShadowsEnabled, uCloudVolTex
            );
            float sunShadowRaw = sampleSunShadowRaw(vWorldPos, N, L);
            float directSunVis = cloudVis * mix(0.26, 1.0, sunShadowRaw);
            vec3 sunLightCol = getCelestialLightColor(sunDir, uStormFactor);
            float NdotL = max(dot(N, L), 0.0);
            float NdotV = max(dot(N, V), 0.001);
            float NdotH = max(dot(N, H), 0.0);
            float VdotH = max(dot(V, H), 0.0);
            float hemi = N.y * 0.5 + 0.5;
            vec3 ambient = getCelestialAmbient(sunDir, uStormFactor, hemi);

            // Cook-Torrance GGX PBR microfacet shading (derived seamlessly from per-material gloss & specStr)
            float roughness = clamp(sqrt(2.0 / (specPow + 2.0)), 0.10, 0.88);
            float a = roughness * roughness;
            float a2 = a * a;
            float dDenom = NdotH * NdotH * (a2 - 1.0) + 1.0;
            float ggxD = a2 / max(3.14159265 * dDenom * dDenom, 0.0002);
            float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
            float gV = NdotV / max(NdotV * (1.0 - k) + k, 0.001);
            float gL = NdotL / max(NdotL * (1.0 - k) + k, 0.001);
            float f0Val = clamp(0.03 + specStr * 0.06, 0.03, 0.16);
            float fresnelH = f0Val + (1.0 - f0Val) * pow(max(1.0 - VdotH, 0.0001), 5.0);
            float ggxSpec = clamp((ggxD * gV * gL * fresnelH) / max(4.0 * NdotV * max(NdotL, 0.001), 0.01), 0.0, 4.5);
            float fresnel = pow(max(1.0 - NdotV, 0.0001), 3.4);

            // Subtle grazing sky IBL reflection on glossy hulls, wet rock, and reef fish
            vec3 envRefl = computeAtmosphereSky(reflect(-V, N), sunDir, uStormFactor, uAtmosphereHaze, uTime, false);
            float envWeight = fresnel * (1.0 - roughness * 0.85) * specStr * 0.34;
            vec3 col = base * (ambient + sunLightCol * NdotL * 0.94 * directSunVis)
                + sunLightCol * ggxSpec * NdotL * cloudVis * sunShadowRaw * (0.75 + specStr * 0.65)
                + envRefl * envWeight;

            // Live 3D FFT-warped RGB Chromatic Voronoi Caustics projected onto submerged hulls, pier pilings, boulders, buoys & fish!
            if (uPatternType != 4 && vWorldPos.y < 0.04) {
                float subDepth = max(0.0, -vWorldPos.y);
                if (uCausticIntensity > 0.01) {
                    vec4 surfN = texture(uNormTex0, vWorldPos.xz / max(uTileL0, 1.0));
                    vec2 surfSlope = (surfN.rg * 2.0 - 1.0) * 1.45;
                    vec2 caustUv = vWorldPos.xz * 0.62 + vWorldPos.y * 0.18 + L.xz * subDepth * 0.28 + surfSlope * clamp(subDepth * 0.22, 0.05, 0.95);
                    vec2 disp = vec2(0.034, 0.017);
                    vec3 cRgb = vec3(
                        causticPattern(caustUv + disp, uTime * 1.08),
                        causticPattern(caustUv, uTime * 1.08),
                        causticPattern(caustUv - disp, uTime * 1.08)
                    );
                    float topFacing = clamp(N.y * 0.55 + 0.55, 0.15, 1.0);
                    float depthFade = exp(-subDepth * (0.28 / max(uWaterClarity, 0.22)));
                    col += cRgb * sunLightCol * uCausticIntensity * depthFade * topFacing * cloudVis * mix(0.18, 1.0, sunShadowRaw) * 0.76;
                }

                // Underwater Beer-Lambert body tint (gentler when camera itself is submerged so underwater hulls & fish shine!)
                float attenRate = (uCameraUnderwater == 1) ? 0.38 : 1.50;
                float subAtten = exp(-subDepth * attenRate);
                col = mix(vec3(0.008, 0.12, 0.24) * mix(0.24, 1.0, getDayFactor(sunDir)), col, clamp(subAtten, 0.0, 1.0));
            }

            if (uCameraUnderwater == 1 && uPatternType != 4) {
                float camDist = length(vWorldPos - uCamPos);
                float uFog = 1.0 - exp(-camDist * (0.072 / max(uWaterClarity, 0.24)));
                vec3 underFogCol = mix(vec3(0.008, 0.14, 0.26), vec3(0.015, 0.28, 0.38), clamp(uWaterClarity * 0.85, 0.0, 1.0));
                col = mix(col, underFogCol, clamp(uFog, 0.0, 0.95));
            }

            if (uColor.a < 0.95) {
                col += vec3(0.45, 0.80, 0.98) * fresnel * 0.65;
            }
            fragColor = vec4(acesToneMap(col * 1.12), uColor.a);
        }
    """

    // =========================================================================
    // 5. INSTANCED 3D PBF FLUID SPHERE SHADER (Inspect Mode)
    // =========================================================================
    const val PBF_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec3 aNormal;
        layout(location = 2) in vec4 aInstancePosFoam;

        uniform mat4 uViewProj;
        uniform float uParticleRadius;

        out vec3 vWorldPos;
        out vec3 vNormal;
        out float vFoam;
        out float vHeight;

        void main() {
            float r = uParticleRadius * (1.0 + aInstancePosFoam.w * 0.14);
            vec3 world = aInstancePosFoam.xyz + aPos * r;
            vWorldPos = world;
            vNormal = normalize(aNormal);
            vFoam = aInstancePosFoam.w;
            vHeight = aInstancePosFoam.y;
            gl_Position = uViewProj * vec4(world, 1.0);
        }
    """

    const val PBF_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in vec3 vWorldPos;
        in vec3 vNormal;
        in float vFoam;
        in float vHeight;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;

        void main() {
            vec3 N = normalize(vNormal);
            vec3 L = normalize(uSunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            vec3 H = normalize(L + V);

            float diff = max(dot(N, L), 0.0);
            float fresnel = pow(max(1.0 - max(dot(N, V), 0.0), 0.0001), 3.0);
            float spec = pow(max(dot(N, H), 0.0001), 64.0);

            vec3 deepAqua = vec3(0.03, 0.34, 0.64);
            vec3 shallowCyan = vec3(0.16, 0.78, 0.88);
            vec3 fluidBase = mix(deepAqua, shallowCyan, clamp(vHeight / 2.6, 0.0, 1.0));
            vec3 foamWhite = vec3(0.92, 0.98, 1.0);

            vec3 albedo = mix(fluidBase, foamWhite, smoothstep(0.18, 0.82, vFoam));
            vec3 col = albedo * (0.42 + 0.65 * diff) + vec3(0.55, 0.90, 1.0) * fresnel * 0.42 + vec3(1.0) * spec * 0.85;
            fragColor = vec4(col, 0.90);
        }
    """

    // =========================================================================
    // 6. VOLUMETRIC SEA SPRAY MIST & RAIN STREAK SHADER
    // =========================================================================
    const val PARTICLE_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec4 aPosSize; // xyz = pos, w = size
        layout(location = 1) in float aAlpha;

        uniform mat4 uViewProj;
        out float vAlpha;

        void main() {
            vAlpha = aAlpha;
            gl_Position = uViewProj * vec4(aPosSize.xyz, 1.0);
            float dist = max(gl_Position.w, 1.0);
            gl_PointSize = clamp(aPosSize.w * 210.0 / dist, 2.5, 34.0);
        }
    """

    val PARTICLE_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        in float vAlpha;
        out vec4 fragColor;

        uniform vec3 uColor;
        uniform int uIsRain;

        $GLSL_NOISE_COMMON

        void main() {
            vec2 c = gl_PointCoord - vec2(0.5);
            if (uIsRain == 1) {
                // Fine, delicate raindrop streak with slight natural wind slant
                float sx = c.x + c.y * 0.14;
                float streak = exp(-sx * sx * 145.0) * (1.0 - smoothstep(0.14, 0.48, abs(c.y)));
                if (streak < 0.04) discard;
                fragColor = vec4(uColor, streak * vAlpha);
            } else {
                float r2 = dot(c, c);
                if (r2 > 0.25) discard;
                float puff = valueNoise(gl_PointCoord * 4.5 + vec2(vAlpha * 3.0));
                float radial = pow(max(1.0 - r2 * 4.0, 0.0001), 1.6);
                float soft = radial * (0.58 + puff * 0.55);
                fragColor = vec4(uColor, clamp(soft * vAlpha, 0.0, 0.85));
            }
        }
    """

    // =========================================================================
    // 7. INSTANCED BILLOWING MIST CLOUDS, SUNLIT DROPLET CLUSTERS & 3D BUBBLES
    // =========================================================================
    const val SPRAY_BILLBOARD_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec2 aQuadPos;      // [-1..1] billboard quad corners
        layout(location = 1) in vec4 aInstPosSize;  // xyz = world position, w = world radius (m)
        layout(location = 2) in vec4 aInstVelAlpha; // xyz = velocity, w = <0 bubble, 0..1.5 mist, >1.5 (2+alpha) droplet cluster

        uniform mat4 uViewProj;
        uniform vec3 uCamRight;
        uniform vec3 uCamUp;
        uniform float uTime;

        out vec2 vUv;
        out vec3 vWorldPos;
        out float vAlpha;
        out float vStyle; // -1.0 = bubble, 0.0 = billowing mist cloud, +1.0 = sunlit droplet cluster
        out float vSeed;

        void main() {
            vec3 center = aInstPosSize.xyz;
            float size = aInstPosSize.w;
            vec3 vel = aInstVelAlpha.xyz;
            float encoded = aInstVelAlpha.w;

            vec2 local = aQuadPos;
            float seed = fract(sin(dot(center.xz + vec2(size * 13.7, vel.y * 5.3), vec2(12.9898, 78.233))) * 43758.5453);
            vec3 worldPos;

            if (encoded < 0.0) {
                // Crisp spherical 3D rising underwater bubble
                vStyle = -1.0;
                vAlpha = -encoded;
                worldPos = center + (uCamRight * local.x + uCamUp * local.y) * size;
            } else if (encoded > 1.5) {
                // Fine velocity-stretched spray jet filaments & sunlit micro-droplets aligned along ballistic arc
                vStyle = 1.0;
                vAlpha = clamp(encoded - 2.0, 0.0, 1.0);
                vec2 velProj = vec2(dot(vel, uCamRight), dot(vel, uCamUp));
                float speed2D = length(velProj);
                vec2 dir2D = (speed2D > 0.20) ? (velProj / speed2D) : vec2(0.0, 1.0);
                vec2 perp2D = vec2(-dir2D.y, dir2D.x);
                float stretch = 1.0 + clamp(speed2D * 0.20, 0.0, 1.75);
                vec2 stretched = perp2D * (local.x * size * 0.82) + dir2D * (local.y * size * stretch);
                worldPos = center + uCamRight * stretched.x + uCamUp * stretched.y;
            } else {
                // Soft, randomly rotated billowing V-wing mist cloud (zero directional hair-comb streaks)
                vStyle = 0.0;
                vAlpha = encoded;
                float ang = seed * 6.28318 + uTime * (0.22 + seed * 0.28);
                float ca = cos(ang);
                float sa = sin(ang);
                vec2 rotLocal = vec2(local.x * ca - local.y * sa, local.x * sa + local.y * ca);
                worldPos = center + (uCamRight * rotLocal.x + uCamUp * rotLocal.y) * size;
            }

            vUv = local;
            vWorldPos = worldPos;
            vSeed = seed;
            gl_Position = uViewProj * vec4(worldPos, 1.0);
        }
    """

    val SPRAY_BILLBOARD_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler3D;
        in vec2 vUv;
        in vec3 vWorldPos;
        in float vAlpha;
        in float vStyle;
        in float vSeed;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uStormFactor;
        uniform float uTime;
        uniform sampler2D uSceneDepthTex;
        uniform int uHasDepth;
        uniform vec2 uInvViewport;
        uniform vec2 uNearFar;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        float linearizeDepth(float d, float nearP, float farP) {
            return (nearP * farP) / max(farP - d * (farP - nearP), 0.0001);
        }

        void main() {
            float r2 = dot(vUv, vUv);
            if (r2 > 1.0) discard;

            vec3 sunDir = normalize(uSunDir);
            vec3 L = getCelestialLightDir(sunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            float dayF = getDayFactor(sunDir);

            float softFade = 1.0;
            if (uHasDepth == 1) {
                vec2 screenUv = clamp(gl_FragCoord.xy * uInvViewport, vec2(0.001), vec2(0.999));
                float partZ = linearizeDepth(gl_FragCoord.z, uNearFar.x, uNearFar.y);
                float sceneZ = linearizeDepth(texture(uSceneDepthTex, screenUv).r, uNearFar.x, uNearFar.y);
                softFade = smoothstep(0.0, 0.16, max(sceneZ - partZ, 0.0));
            }

            if (vStyle < -0.5) {
                // 3D underwater buoyant bubble with crisp Fresnel turquoise rim & pinpoint glint
                float r = sqrt(r2);
                float rim = smoothstep(0.32, 0.92, r) * (1.0 - smoothstep(0.92, 1.0, r));
                float glint = 1.0 - smoothstep(0.02, 0.36, length(vUv - vec2(-0.30, 0.32)));
                vec3 bubCol = (vec3(0.42, 0.88, 0.96) * (0.55 + rim * 0.95) + vec3(0.96, 0.99, 1.0) * glint * 1.15) * mix(0.32, 1.0, dayF);
                float bubAlpha = clamp((rim * 0.65 + glint * 0.85 + 0.10) * vAlpha * softFade, 0.0, 0.88);
                fragColor = vec4(acesToneMap(bubCol), bubAlpha);
                return;
            }

            vec3 sunCol = getCelestialLightColor(sunDir, uStormFactor);

            if (vStyle > 0.5) {
                // Feathered atomized water-spray streak + pinpoint sunlit micro-droplet glints (no polka-dot blobs)
                vec2 anisoUv = vec2(vUv.x * 2.1, vUv.y * 0.95);
                float streakFlow = valueNoise(vec2(anisoUv.x * 2.2 + vSeed * 13.7, anisoUv.y * 1.4 - uTime * 2.4));
                float fineBreakup = valueNoise(vec2(anisoUv.x * 4.8 + vSeed * 7.1, anisoUv.y * 2.6 + streakFlow * 1.2));
                float radial = pow(max(1.0 - r2, 0.0001), 1.85);
                float wispMask = radial * smoothstep(0.24, 0.82, streakFlow * 0.58 + fineBreakup * 0.42 + radial * 0.28);

                float dropMask = 0.0;
                float glintMask = 0.0;
                for (int i = 0; i < 10; i++) {
                    float fi = float(i);
                    float a = fract(sin((vSeed * 43.1 + fi * 19.7) * 12.9898) * 43758.5453) * 6.28318;
                    float radDist = 0.10 + 0.68 * fract(sin((vSeed * 71.3 + fi * 31.1) * 78.233) * 19341.23);
                    vec2 center = vec2(cos(a) * 0.72, sin(a)) * radDist;
                    float beadR = 0.024 + 0.026 * fract(sin((vSeed * 29.5 + fi * 47.9) * 37.719) * 28411.7);
                    float d = length(vUv - center);
                    float bead = (1.0 - smoothstep(beadR * 0.35, beadR, d)) * radial;
                    float spec = 1.0 - smoothstep(beadR * 0.05, beadR * 0.45, length(vUv - (center + vec2(-0.18, 0.22) * beadR)));
                    dropMask = max(dropMask, bead);
                    glintMask = max(glintMask, spec * bead);
                }

                float totalMask = clamp(wispMask * 0.66 + dropMask * 0.72, 0.0, 1.0);
                if (totalMask < 0.02) discard;

                vec3 beadWater = mix(vec3(0.76, 0.93, 0.98) * mix(0.24, 1.0, dayF), sunCol, 0.68 + dropMask * 0.28);
                float backSparkle = pow(clamp(dot(-V, L), 0.0001, 1.0), 2.2) * (1.0 - uStormFactor * 0.45);
                vec3 col = beadWater + sunCol * (glintMask * 1.15 + backSparkle * 0.58);
                float alpha = clamp(totalMask * vAlpha * softFade * 0.76, 0.0, 0.72);
                fragColor = vec4(acesToneMap(col * 1.15), alpha);
                return;
            }

            // Isotropic domain-warped billowing sea-mist wisp (soft feathered edges without circular cutouts)
            vec2 p = vUv * 2.15 + vec2(vSeed * 17.3, vSeed * 11.9);
            mat2 rotA = mat2(0.80, -0.60, 0.60, 0.80);
            mat2 rotB = mat2(0.54, 0.84, -0.84, 0.54);
            vec2 warp = vec2(
                valueNoise(rotA * p * 1.05 + vec2(uTime * 0.35, 1.7)) - 0.5,
                valueNoise(rotB * p * 1.15 + vec2(4.2, -uTime * 0.30)) - 0.5
            );
            vec2 wp = p + warp * 0.84;
            float n1 = valueNoise(rotA * wp * 1.25);
            float n2 = valueNoise(rotB * wp * 2.55 + vec2(3.1, 6.4));
            float n3 = valueNoise(rotA * wp * 5.10 + vec2(n1 * 1.2, n2 * 1.2));
            float cloud = n1 * 0.48 + n2 * 0.34 + n3 * 0.18;

            float radial = pow(max(1.0 - r2, 0.0001), 1.85);
            float billow = smoothstep(0.30, 0.86, cloud + radial * 0.28);
            float frothPocket = smoothstep(0.54, 0.88, n2 * 0.55 + n3 * 0.45) * radial;
            float density = clamp(radial * billow * 0.64 + frothPocket * 0.26, 0.0, 1.0);
            if (density < 0.015) discard;

            vec3 mistShadow = getCelestialAmbient(sunDir, uStormFactor, 0.65) * 1.65;
            float topLit = clamp(vUv.y * 0.34 + 0.64 + frothPocket * 0.32, 0.0, 1.0);
            float backLight = pow(clamp(dot(-V, L), 0.0001, 1.0), 2.4) * (1.0 - radial * 0.38) * (1.0 - uStormFactor * 0.48);
            vec3 col = mix(mistShadow, sunCol, topLit) + sunCol * (backLight * 0.72 + frothPocket * 0.22);

            float alpha = clamp(density * vAlpha * softFade * 0.48, 0.0, 0.44);
            fragColor = vec4(acesToneMap(col * 1.12), alpha);
        }
    """

    // =========================================================================
    // 8. DUAL-LAYER WATERLINE-ANCHORED 3D CURLING HULL SPRAY SHEET SHADER
    // =========================================================================
    const val SPRAY_SHEET_VERT = """#version 300 es
        precision highp float;
        precision highp int;
        layout(location = 0) in vec3 aPos;
        layout(location = 1) in vec4 aSheetData;  // x = u (0=waterline root..1=outer lip), y = v (0=bow..1=stern), z = alpha, w = jetSpeed
        layout(location = 2) in vec2 aLayerSlope; // x = layerId (0=inner liquid curl, 1=outer frothy crest), y = curlSlope (-1..1)

        uniform mat4 uViewProj;

        out vec3 vWorldPos;
        out vec2 vUv;
        out float vAlpha;
        out float vJetSpeed;
        out float vLayerId;
        out float vCurlSlope;

        void main() {
            vWorldPos = aPos;
            vUv = aSheetData.xy;
            vAlpha = aSheetData.z;
            vJetSpeed = aSheetData.w;
            vLayerId = aLayerSlope.x;
            vCurlSlope = aLayerSlope.y;
            gl_Position = uViewProj * vec4(aPos, 1.0);
        }
    """

    val SPRAY_SHEET_FRAG = """#version 300 es
        precision highp float;
        precision highp int;
        precision highp sampler3D;
        in vec3 vWorldPos;
        in vec2 vUv;
        in float vAlpha;
        in float vJetSpeed;
        in float vLayerId;
        in float vCurlSlope;
        out vec4 fragColor;

        uniform vec3 uCamPos;
        uniform vec3 uSunDir;
        uniform float uStormFactor;
        uniform float uTime;

        $GLSL_TONEMAP_COMMON
        $GLSL_NOISE_COMMON
        $GLSL_SKY_COMMON

        void main() {
            if (vAlpha <= 0.01) discard;
            float u = clamp(vUv.x, 0.0, 1.0);
            float v = clamp(vUv.y, 0.0, 1.0);
            float isOuter = step(0.5, vLayerId);

            // 2-stage turbulent curl domain warping -> organic branching froth fingers
            float flow = uTime * (1.70 + vJetSpeed * 0.48 + isOuter * 0.35);
            vec2 pBase = vec2(u * (2.6 + isOuter * 0.8) - flow, v * (6.8 + isOuter * 1.8) + isOuter * 4.3);
            mat2 rot1 = mat2(0.80, -0.60, 0.60, 0.80);
            mat2 rot2 = mat2(0.54, 0.84, -0.84, 0.54);
            float wX = valueNoise(rot1 * pBase * 1.15 + vec2(1.9, 4.3)) - 0.5;
            float wY = valueNoise(rot2 * pBase * 1.30 + vec2(7.1, 2.6)) - 0.5;
            vec2 warped = pBase + vec2(wX, wY) * (0.90 + u * 1.25);

            float fLarge = valueNoise(rot1 * vec2(warped.x * 1.05, warped.y * 1.65));
            float fMid = valueNoise(rot2 * vec2(warped.x * 2.25 - flow * 0.40, warped.y * 2.85) + vec2(3.4, 1.8));
            float fFine = valueNoise(rot1 * (warped * 4.90 - vec2(flow * 0.85, 0.0)) + vec2(fLarge * 1.55, fMid * 1.55));
            float frothFingers = fLarge * 0.46 + fMid * 0.34 + fFine * 0.20;

            float edgeProfile = fLarge * 0.52 + fMid * 0.32 + fFine * 0.16;
            float irregularReach = 1.0 - smoothstep(0.36 + edgeProfile * 0.46, 0.66 + edgeProfile * 0.34, u);
            float tornCrest = smoothstep(0.14 + u * (0.58 + isOuter * 0.10), 0.90, frothFingers + (1.0 - u) * (0.48 - isOuter * 0.12));

            float rootBlend = smoothstep(0.0, mix(0.035, 0.14, isOuter), u);
            float bowSternFade = smoothstep(0.0, 0.12, v) * (1.0 - smoothstep(0.82, 1.0, v));

            float liquidVeil = (1.0 - isOuter) * (1.0 - smoothstep(0.06, 0.62, u)) * (0.56 + 0.44 * fLarge);
            float frothyPlumes = smoothstep(0.28 + isOuter * 0.08, 0.80, frothFingers + (1.0 - u) * 0.18) * (0.42 + 0.58 * smoothstep(0.06, 0.44, u));
            float dropletFlecks = pow(clamp(fFine * fMid * 1.65, 0.0, 1.0), 3.0) * smoothstep(0.25, 0.82, u);
            float density = clamp(max(liquidVeil * 0.84, frothyPlumes * 0.96 + dropletFlecks * 0.55) * irregularReach * tornCrest * rootBlend * bowSternFade, 0.0, 1.0);
            if (density < 0.015) discard;

            vec3 sunDir = normalize(uSunDir);
            vec3 L = getCelestialLightDir(sunDir);
            vec3 V = normalize(uCamPos - vWorldPos);
            float dayF = getDayFactor(sunDir);
            vec3 sunWhite = getCelestialLightColor(sunDir, uStormFactor);
            vec3 aquaBase = mix(vec3(0.36, 0.78, 0.88), vec3(0.40, 0.52, 0.62), uStormFactor) * mix(0.22, 1.0, dayF);
            vec3 curlShadow = getCelestialAmbient(sunDir, uStormFactor, 0.62) * 1.65;

            float archLight = clamp(0.58 + vCurlSlope * 0.32 + isOuter * 0.16, 0.28, 1.0);
            float foamMix = clamp(smoothstep(0.05, 0.42, u) * 0.72 + frothyPlumes * 0.45 + isOuter * 0.30, 0.0, 1.0);
            vec3 shadedFoam = mix(curlShadow, sunWhite, archLight);
            float backLight = pow(clamp(dot(-V, L), 0.0001, 1.0), 2.2) * (1.0 - uStormFactor * 0.45);
            vec3 col = mix(aquaBase * (0.72 + 0.34 * archLight), shadedFoam, foamMix) + sunWhite * (backLight * (0.55 + isOuter * 0.35) + dropletFlecks * 0.75);

            float maxLayerAlpha = mix(0.86, 0.74, isOuter);
            float finalAlpha = clamp(density * vAlpha * mix(0.94, 0.82, isOuter), 0.0, maxLayerAlpha);
            fragColor = vec4(acesToneMap(col * 1.15), finalAlpha);
        }
    """
}
